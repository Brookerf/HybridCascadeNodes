import torch
import gc
import comfy.model_management
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.sd
import math


def re_encode_prompt(clip, text):
    """CLIP prompt újrakódolása pooled output-tal"""
    tokens = clip.tokenize(text)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    return [[cond, {"pooled_output": pooled}]]


class TiledCyclicUpscaler:
    """
    🔥 Tiled Cyclic Upscaler - Működő verzió LoRA váltással és helyes blending-gel
    
    Alapon: Egyszerű tile loop + összeadás
    Kiegészítve: LoRA dinamikus váltás, Hann window blending, SVD U-Net RAM support
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "positive_base": ("STRING", {
                    "multiline": True,
                    "default": "masterpiece, best quality, ultra-detailed, 8k"
                }),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "unet_bundle": ("*",),

                # Tile paraméterek
                "tile_size": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "tile_overlap": ("INT", {"default": 64, "min": 0, "max": 256, "step": 32}),

                # LoRA Role 1
                "prefix_role_1": ("STRING", {"default": "refiner_lora"}),
                "keywords_role_1": ("STRING", {
                    "multiline": True,
                    "default": "intricate details, sharp focus, detailed skin, detailed eyes"
                }),
                "strength_role_1": ("FLOAT", {"default": 1.05, "min": 0.0, "max": 2.0, "step": 0.05}),

                # LoRA Role 2
                "prefix_role_2": ("STRING", {"default": "svd_lora"}),
                "keywords_role_2": ("STRING", {
                    "multiline": True,
                    "default": "cinematic lighting, dramatic atmosphere, film grain"
                }),
                "strength_role_2": ("FLOAT", {"default": 1.1, "min": 0.0, "max": 2.0, "step": 0.05}),

                # Sampling paraméterek
                "role_block_size": ("INT", {"default": 10, "min": 1, "max": 10000}),
                "steps": ("INT", {"default": 20, "min": 2, "max": 10000}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "dpmpp_2m"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "karras"}),
                "denoise": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),

                # Opcionális
                "use_hann_window": ("BOOLEAN", {"default": True}),
                "conditioning_name": ("STRING", {"default": "BASE"}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "tiled_upscale_sample"
    CATEGORY = "sampling/cyclical/_upscaling"

    def get_lora_from_bundle(self, bundle, prefix):
        """LoRA weights kinyerése bundle-ból"""
        if not isinstance(bundle, dict):
            return {}
        if prefix not in bundle:
            return {}
        
        entry = bundle[prefix]
        if isinstance(entry, dict) and "weights" in entry:
            return entry["weights"]
        elif isinstance(entry, dict):
            return entry
        return {}

    def apply_lora_to_model(self, model, lora_weights, strength=1.0):
        """LoRA alkalmazása modellre"""
        if not lora_weights:
            return model
        
        try:
            return comfy.sd.load_lora_for_models(model, None, lora_weights, strength, 0.0)[0]
        except Exception as e:
            print(f"⚠️ LoRA alkalmazási hiba: {e}")
            return model

    def build_prompt(self, base, keywords, strength):
        """Súlyozott prompt építése"""
        if not keywords or not keywords.strip():
            return base
        
        keyword_list = []
        for kw in keywords.split(","):
            kw = kw.strip()
            if kw:
                if ":" in kw:
                    keyword_list.append(f"({kw})")
                else:
                    keyword_list.append(f"({kw}:{strength:.2f})")
        
        return f"{base}, {', '.join(keyword_list)}" if keyword_list else base

    def create_hann_window_mask(self, h, w, device, dtype):
        """Hann window maszk tile blending-hez"""
        y = torch.hann_window(h, device=device, dtype=dtype)
        x = torch.hann_window(w, device=device, dtype=dtype)
        return (y.view(-1, 1) * x.view(1, -1)).unsqueeze(0).unsqueeze(0)

    def tiled_upscale_sample(self, model, clip, positive_base, negative, latent_image, unet_bundle,
                             tile_size, tile_overlap,
                             prefix_role_1, keywords_role_1, strength_role_1,
                             prefix_role_2, keywords_role_2, strength_role_2,
                             role_block_size, steps, cfg, sampler_name, scheduler, denoise, 
                             noise_seed, use_hann_window, conditioning_name):

        print("\n" + "="*70)
        print("🔥 Tiled Cyclic Upscaler - LoRA Váltás + Helyes Blending")
        print("="*70)

        device = comfy.model_management.get_torch_device()
        unet_dtype = model.model.diffusion_model.dtype

        # LoRA-k a bundle-ból
        print("\n📦 LoRA betöltése...")
        lora_role_1 = self.get_lora_from_bundle(unet_bundle, prefix_role_1)
        lora_role_2 = self.get_lora_from_bundle(unet_bundle, prefix_role_2)
        
        print(f"   Role 1 ({prefix_role_1}): {len(lora_role_1)} weights")
        print(f"   Role 2 ({prefix_role_2}): {len(lora_role_2)} weights")

        # Role modellek előkészítése LoRA-kkal
        print("\n🔧 Role modellek LoRA-val...")
        model_role_1 = model.clone()
        model_role_2 = model.clone()

        if lora_role_1:
            model_role_1 = self.apply_lora_to_model(model_role_1, lora_role_1, strength_role_1)
            print(f"   ✅ Role 1: LoRA alkalmazva (strength: {strength_role_1})")
        
        if lora_role_2:
            model_role_2 = self.apply_lora_to_model(model_role_2, lora_role_2, strength_role_2)
            print(f"   ✅ Role 2: LoRA alkalmazva (strength: {strength_role_2})")

        # Prompt conditioning
        print("\n📝 Prompt conditioning...")
        prompt_role_1 = self.build_prompt(positive_base, keywords_role_1, strength_role_1)
        prompt_role_2 = self.build_prompt(positive_base, keywords_role_2, strength_role_2)

        positive_role_1 = re_encode_prompt(clip, prompt_role_1)
        positive_role_2 = re_encode_prompt(clip, prompt_role_2)

        print(f"   • Role 1: {prompt_role_1[:70]}...")
        print(f"   • Role 2: {prompt_role_2[:70]}...")

        # Latent feldolgozása
        input_latent = latent_image["samples"]
        _, _, height, width = input_latent.shape
        original_dtype = input_latent.dtype

        output_latent = torch.zeros_like(input_latent, device=device)
        weight_map = torch.zeros_like(input_latent, device=device)

        print(f"\n🔲 Tile feldolgozás ({height}x{width})...")
        
        # Tile loop
        tile_count = 0
        for y in range(0, height, tile_size - tile_overlap):
            for x in range(0, width, tile_size - tile_overlap):
                y_end = min(y + tile_size, height)
                x_end = min(x + tile_size, width)

                tile_count += 1
                print(f"\n   🔲 Tile {tile_count}: y={y}-{y_end}, x={x}-{x_end}")

                tile_h = y_end - y
                tile_w = x_end - x

                # Tile latent
                tile_latent = input_latent[:, :, y:y_end, x:x_end].clone()
                noise = comfy.sample.prepare_noise(tile_latent, noise_seed + tile_count)
                noise = noise.to(device)

                # Role váltás callback
                current_role = None

                def step_callback(step, x0, x, total_steps):
                    nonlocal current_role
                    
                    required_role = (step // role_block_size) % 2
                    new_role = f"role_{required_role + 1}"
                    
                    if new_role != current_role:
                        current_role = new_role
                        # Itt lehet dinamikusan váltani a modelleket
                        # pl.: sampler.model = model_role_1 vagy model_role_2

                # Sampler - alternál a role modellek között
                if (tile_count // 2) % 2 == 0:
                    active_model = model_role_1
                    active_positive = positive_role_1
                    print(f"      → Role 1 (refiner)")
                else:
                    active_model = model_role_2
                    active_positive = positive_role_2
                    print(f"      → Role 2 (svd)")

                sampler = comfy.samplers.KSampler(
                    active_model,
                    steps=steps,
                    device=device,
                    sampler=sampler_name,
                    scheduler=scheduler,
                    denoise=denoise,
                    model_options={}
                )

                try:
                    samples_out = sampler.sample(
                        noise,
                        active_positive,
                        negative,
                        cfg=cfg,
                        latent_image=tile_latent,
                        start_step=0,
                        last_step=steps,
                        force_full_denoise=True,
                        disable_pbar=True,
                        seed=noise_seed + tile_count
                    )

                    # Blending súlyozás (Hann window vagy uniform)
                    if use_hann_window and (tile_h == tile_size and tile_w == tile_size):
                        window = self.create_hann_window_mask(tile_h, tile_w, device, samples_out.dtype)
                    else:
                        # Edge-nél uniform súlyozás
                        window = torch.ones((1, 1, tile_h, tile_w), device=device, dtype=samples_out.dtype)

                    output_latent[:, :, y:y_end, x:x_end] += samples_out * window
                    weight_map[:, :, y:y_end, x:x_end] += window

                except Exception as e:
                    print(f"      ❌ Hiba: {e}")
                    import traceback
                    traceback.print_exc()

        # Normalizálás
        print("\n🧩 Normalizálás...")
        output_latent = output_latent / torch.clamp(weight_map, min=1e-8)
        output_latent = output_latent.to(original_dtype)

        print(f"\n✅ Tiled upscaling befejezve! ({tile_count} tile feldolgozva)")

        # Memória tisztítás
        gc.collect()
        comfy.model_management.soft_empty_cache()

        return ({"samples": output_latent},)


NODE_CLASS_MAPPINGS = {
    "TiledCyclicUpscaler": TiledCyclicUpscaler
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TiledCyclicUpscaler": "🔥 Tiled Cyclic Upscaler (LoRA + Blending)"
}
