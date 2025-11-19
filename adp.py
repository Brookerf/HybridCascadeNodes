import torch
import gc
import comfy.model_management
import comfy.utils
import comfy.sample
import comfy.samplers
import traceback

class PhobosEngineSampler:
    """
    🔥 Phobos Engine Sampler – Base + 2 LoRA egyszerre, eloszlatva
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip_bundle": ("*",),
                "unet_bundle": ("*",),
                "positive_prompt": ("STRING", {"multiline": True, "default": "masterpiece, best quality, beautiful woman"}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "ugly, disfigured, bad anatomy"}),
                "latent_image": ("LATENT",),
                "conditioning_name": ("STRING", {"default": "BASE"}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 10000}),
                "lora1_prefix": ("STRING", {"default": "svd_lora"}),
                "lora2_prefix": ("STRING", {"default": "refiner_lora"}),
                "base_weight": ("FLOAT", {"default": 0.33, "min": 0.0, "max": 1.0, "step": 0.01}),
                "lora1_weight": ("FLOAT", {"default": 0.33, "min": 0.0, "max": 1.0, "step": 0.01}),
                "lora2_weight": ("FLOAT", {"default": 0.34, "min": 0.0, "max": 1.0, "step": 0.01}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS,),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "Neuro/Sampling"

    def re_encode_prompt(self, clip, text):
        tokens = clip.tokenize(text)
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        return [[cond, {"pooled_output": pooled}]]

    def get_lora(self, unet_bundle, prefix):
        return unet_bundle[prefix]["weights"] if prefix in unet_bundle and "weights" in unet_bundle[prefix] else {}

    def sample(self, model, clip_bundle, unet_bundle, positive_prompt, negative_prompt, 
               latent_image, conditioning_name, steps, lora1_prefix, lora2_prefix,
               base_weight, lora1_weight, lora2_weight,
               noise_seed, cfg, sampler_name="dpmpp_2m_sde", scheduler="karras"):

        print("\n" + "="*52)
        print("🔥 PHOBOS ENGINE: BASE + 2 LORA FÚZIÓ")
        print("="*52)

        device = comfy.model_management.get_torch_device()
        target_clip = clip_bundle.get(conditioning_name, next(iter(clip_bundle.values())))
        positive = self.re_encode_prompt(target_clip, positive_prompt)
        negative = self.re_encode_prompt(target_clip, negative_prompt)

        # Patch-ek elkérése RAM-ból, nem file
        lora1_patches = self.get_lora(unet_bundle, lora1_prefix)
        lora2_patches = self.get_lora(unet_bundle, lora2_prefix)

        unet = model.model.diffusion_model
        original_forward = unet.forward

        def patched_forward(x, timesteps=None, context=None, **kwargs):
            try:
                T = base_weight + lora1_weight + lora2_weight
                if T == 0: T = 1.0
                w_base = base_weight / T
                w1 = lora1_weight / T
                w2 = lora2_weight / T

                # BASE
                output_base = original_forward(x, timesteps, context, **kwargs)
                # LoRA1
                model.add_patches(lora1_patches, 1.0)
                output_lora1 = original_forward(x, timesteps, context, **kwargs)
                model.add_patches(lora1_patches, -1.0)
                # LoRA2
                model.add_patches(lora2_patches, 1.0)
                output_lora2 = original_forward(x, timesteps, context, **kwargs)
                model.add_patches(lora2_patches, -1.0)
                # LINEÁRIS ELTOLÁS FÚZIÓ
                return output_base * w_base + output_lora1 * w1 + output_lora2 * w2

            except Exception as e:
                print("PhobosEngine PATCH ERROR!")
                print(e)
                return original_forward(x, timesteps, context, **kwargs)

        unet.forward = patched_forward

        output_latent = latent_image
        try:
            print(f"🎬 PHOBOS GENERÁLÁS ({steps} lépés, seed={noise_seed})")
            sampler = comfy.samplers.KSampler(
                model, steps=steps, device=device, sampler=sampler_name, scheduler=scheduler, denoise=1.0
            )
            noise = comfy.sample.prepare_noise(latent_image["samples"], noise_seed)
            samples_out = sampler.sample(
                noise, positive, negative, cfg=cfg, latent_image=latent_image["samples"]
            )
            output_latent = {"samples": samples_out}
        except Exception as e:
            print("PhobosEngine ERROR:", e)
            traceback.print_exc()
            output_latent = latent_image
        finally:
            unet.forward = original_forward
            gc.collect()
            torch.cuda.empty_cache()
            print("[PhobosEngine] model state restored\n")

        return (output_latent,)

NODE_CLASS_MAPPINGS = { "PhobosEngineSampler": PhobosEngineSampler }
NODE_DISPLAY_NAME_MAPPINGS = { "PhobosEngineSampler": "🔥 Phobos Engine Sampler" }
