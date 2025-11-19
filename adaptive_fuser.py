import torch
import gc
import comfy.model_management
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.sd
import torch.nn.functional as F

class DirectLoRALatentUpscaler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "unet_bundle": ("*",),  # RAM-ból (workflow)
                "samples": ("LATENT",),
                "lora_prefix": ("STRING", {"default": "latent_upscaler"}),
                "scale_by": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.1}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"
    CATEGORY = "latent/upscaling/_experimental"

    def upscale(self, model, clip, unet_bundle, samples, lora_prefix, scale_by, strength):

        print("[Direct LoRA Upscaler] Initializing (RAM-based)...")

        # LoRA patch-ek kinyerése RAM-ból, nem fájlból!
        if lora_prefix not in unet_bundle or "weights" not in unet_bundle[lora_prefix]:
            raise ValueError(f"No LoRA weights found in unet_bundle with prefix '{lora_prefix}'.")
        
        upscaler_patches = unet_bundle[lora_prefix]["weights"]
        print(f"[Direct LoRA Upscaler] Loaded {len(upscaler_patches)} LoRA tensors from RAM.")

        upscaler_model = model.clone()
        temp_clip = clip.clone()
        upscaler_model, _ = comfy.sd.load_lora_for_models(upscaler_model, temp_clip, upscaler_patches, 1.0, 1.0)
        del temp_clip
        print("[Direct LoRA Upscaler] Base model patched with upscaler LoRA.")

        lr_latent = samples["samples"]
        h, w = lr_latent.shape[2], lr_latent.shape[3]
        target_height = int(h * scale_by)
        target_width = int(w * scale_by)
        print(f"[Direct LoRA Upscaler] Performing base upscale to {target_width*8}x{target_height*8}.")
        hr_latent_blurry = F.interpolate(lr_latent, size=(target_height, target_width), mode="bilinear", antialias=False)

        tokens = clip.tokenize("")
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        empty_conditioning = [[cond, {"pooled_output": pooled}]]

        device = comfy.model_management.get_torch_device()

        sampler = comfy.samplers.KSampler(upscaler_model, steps=1, device=device, sampler="dpm_fast", scheduler="karras", denoise=strength, model_options={})
        noise = torch.zeros_like(hr_latent_blurry)
        
        print(f"[Direct LoRA Upscaler] Performing single-step transformation with strength: {strength}...")
        final_samples = sampler.sample(noise, empty_conditioning, empty_conditioning, cfg=1.0, latent_image=hr_latent_blurry, start_step=0, last_step=1, force_full_denoise=True, disable_pbar=True, seed=0)
        print("[Direct LoRA Upscaler] Transformation complete.")

        del upscaler_model
        gc.collect()
        comfy.model_management.soft_empty_cache()
        
        return ({"samples": final_samples},)

NODE_CLASS_MAPPINGS = { "DirectLoRALatentUpscaler": DirectLoRALatentUpscaler }
NODE_DISPLAY_NAME_MAPPINGS = { "DirectLoRALatentUpscaler": "Upscale Latent (Direct LoRA)" }
