import torch
import comfy.model_management
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.sd
import folder_paths
from tqdm.auto import trange

def re_encode_prompt(clip, text):
    tokens = clip.tokenize(text)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    return [[cond, {"pooled_output": pooled}]]

class PromptAwareCyclicSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",), "clip": ("CLIP",),
                "positive_base": ("STRING", {"multiline": True, "default": "masterpiece, best quality, a beautiful painting of a majestic lion in a lush jungle"}),
                "negative": ("CONDITIONING",), "latent_image": ("LATENT",),
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"), ),
                
                "prefix_role_1": ("STRING", {"default": "refiner_lora"}),
                "keywords_role_1": ("STRING", {"multiline": True, "default": "intricate details, sharp focus, 8k, detailed fur, expressive eyes"}),
                
                "prefix_role_2": ("STRING", {"default": "svd_lora"}),
                "keywords_role_2": ("STRING", {"multiline": True, "default": "cinematic lighting, dramatic atmosphere, lush jungle, volumetric light"}),

                "role_block_size": ("INT", {"default": 10, "min": 1, "max": 10000}),
                "keyword_strength": ("FLOAT", {"default": 1.4, "min": 0.0, "max": 4.0, "step": 0.1}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 20, "min": 2, "max": 10000}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "dpmpp_2m"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "karras"}),
            }
        }
        
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "sampling/cyclical"

    def sample(self, model, clip, positive_base, negative, latent_image, ckpt_name,
               prefix_role_1, keywords_role_1, prefix_role_2, keywords_role_2,
               role_block_size, keyword_strength, noise_seed, steps, cfg, sampler_name, scheduler, denoise=1.0):
        
        checkpoint_path = folder_paths.get_full_path("checkpoints", ckpt_name); full_weights = comfy.utils.load_torch_file(checkpoint_path, safe_load=True)
        roles_data = { p: {"keywords": k, "weights": {}} for p, k in [(prefix_role_1, keywords_role_1), (prefix_role_2, keywords_role_2)] }
        for key, tensor in full_weights.items():
            for prefix in roles_data:
                if key.startswith(prefix + '/'): roles_data[prefix]["weights"][key.removeprefix(prefix + '/')] = tensor
        
        latent = latent_image.copy()
        noise = comfy.sample.prepare_noise(latent["samples"], noise_seed)
        device = latent["samples"].device
        pbar = comfy.utils.ProgressBar(steps)
        role_prefixes = [prefix_role_1, prefix_role_2]
        
        # --- VISSZATÉRÉS A CALLBACK LOGIKÁHOZ ---
        sampler = comfy.samplers.KSampler(model, steps=steps, device=device, sampler=sampler_name, scheduler=scheduler, denoise=denoise, model_options=model.model_options)
        
        # Előre elkészítjük a két különböző promptot
        prompt_role_1_text = f"{positive_base}, {', '.join([f'({k.strip()}:{keyword_strength:.2f})' for k in keywords_role_1.split(',') if k.strip()])}"
        prompt_role_2_text = f"{positive_base}, {', '.join([f'({k.strip()}:{keyword_strength:.2f})' for k in keywords_role_2.split(',') if k.strip()])}"
        
        positive_role_1 = re_encode_prompt(clip, prompt_role_1_text)
        positive_role_2 = re_encode_prompt(clip, prompt_role_2_text)

        current_role_index = -1

        # A callback, ami most már a promptot is kezeli
        def step_callback(step, x0, x, total_steps):
            nonlocal current_role_index # Hozzáférés a külső változóhoz
            
            required_role_index = (step // role_block_size) % 2
            
            # Csak akkor avatkozunk be, ha blokkot váltunk
            if required_role_index != current_role_index:
                current_role_index = required_role_index
                active_prefix = role_prefixes[current_role_index]
                inactive_prefix = role_prefixes[1 - current_role_index]

                print(f"\n--- Block Switch (Step {step+1}/{steps}): Switching to Role '{active_prefix}' ---")

                # 1. Modell csere
                temp_model, _ = model.clone(), clip.clone() # A clip klónozása itt már nem szükséges
                inactive_weights = roles_data[inactive_prefix]["weights"]
                if inactive_weights: temp_model, _ = comfy.sd.load_lora_for_models(temp_model, clip, inactive_weights, -1.0, -1.0)
                
                sampler.model = temp_model

                # 2. ÚJ, KULCSFONTOSSÁGÚ LÉPÉS: A sampler belső promptjának frissítése
                # Ez a rész a ComfyUI belső működésétől függ, lehet, hogy finomhangolni kell.
                # A lényeg, hogy a `cfg_guider`-nek adjuk át az új promptot.
                if hasattr(sampler.model, 'set_conds'):
                    if current_role_index == 0:
                        sampler.model.set_conds(positive_role_1, negative)
                    else:
                        sampler.model.set_conds(positive_role_2, negative)

            pbar.update(1)

        samples = sampler.sample(noise, positive_role_1, negative, cfg=cfg, latent_image=latent["samples"], # Indulás az első prompttal
                                 start_step=0, last_step=steps, force_full_denoise=True,
                                 denoise_mask=None, callback=step_callback, disable_pbar=True, seed=noise_seed)

        latent["samples"] = samples
        return (latent,)

NODE_CLASS_MAPPINGS = { "PromptAwareCyclicSampler": PromptAwareCyclicSampler }
NODE_DISPLAY_NAME_MAPPINGS = { "PromptAwareCyclicSampler": "Prompt-Aware Cyclic Sampler" }