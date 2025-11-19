import torch
import comfy.model_management
import comfy.utils
import comfy.sample
import comfy.samplers
import comfy.sd
import folder_paths
import re
import traceback
import torch.nn.functional as F
from comfy.ldm.modules.diffusionmodules.openaimodel import timestep_embedding

class FullyDynamicBlockAwareSampler:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"), ),
                "positive_prompt": ("STRING", {"multiline": True, "default": "masterpiece, best quality, beautiful woman"}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "ugly, disfigured, bad anatomy"}),
                "latent_image": ("LATENT",),
                "prefix_early": ("STRING", {"default": "refiner_lora"}),
                "prefix_late": ("STRING", {"default": "svd_lora"}),
                "switch_at_block": ("INT", {"default": 13, "min": 1, "max": 25, "step": 1, "label": "Switch LoRA after block #"}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "dpmpp_2m"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "karras"}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "sampling/_experimental"

    def re_encode_prompt(self, clip, text):
        tokens = clip.tokenize(text)
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        return [[cond, {"pooled_output": pooled}]]

    def sample(self, model, clip, ckpt_name, positive_prompt, negative_prompt, latent_image,
               prefix_early, prefix_late, switch_at_block,
               noise_seed, steps, cfg, sampler_name, scheduler):

        print("\n" + "="*50)
        print("    FULLY DYNAMIC SAMPLER (v3.3 - STATEFUL)     ")
        print("="*50)
        
        try:
            device = model.model.device
            unet_dtype = model.model.dtype
        except Exception:
            device = comfy.model_management.get_torch_device()
            unet_dtype = torch.float16 if comfy.model_management.should_use_fp16() else torch.float32

        print(f"[DEBUG] Target Device: {device}, Target Dtype: {unet_dtype}")
        print(f"[DEBUG] Checkpoint: {ckpt_name}, Prefixes: '{prefix_early}' / '{prefix_late}', Switch: Block {switch_at_block}")
        print("="*50 + "\n")

        print(f"[DB BUILD] Loading checkpoint '{ckpt_name}'...")
        try:
            checkpoint_path = folder_paths.get_full_path("checkpoints", ckpt_name)
            if not checkpoint_path: raise FileNotFoundError(f"Checkpoint '{ckpt_name}' not found.")
            full_weights = comfy.utils.load_torch_file(checkpoint_path, safe_load=True)
            print("[DB BUILD] Checkpoint loaded.")
        except Exception as e:
            print(f"[ERROR] Failed to load checkpoint file."); traceback.print_exc()
            return (latent_image,)

        print("[OPTIMIZATION] Caching all LoRA tensors to GPU VRAM...")
        lora_cache_gpu = {
            prefix_early: {'unet': {}, 'clip': {}},
            prefix_late: {'unet': {}, 'clip': {}}
        }
        for key, tensor in full_weights.items():
            if not key.startswith((prefix_early + '/', prefix_late + '/')): continue
            prefix_used = prefix_early if key.startswith(prefix_early + '/') else prefix_late
            clean_key = key.split('/', 1)[1]
            if clean_key.startswith("lora_unet_"):
                lora_cache_gpu[prefix_used]['unet'][clean_key] = tensor.to(device, dtype=unet_dtype)
            elif clean_key.startswith("lora_te"):
                lora_cache_gpu[prefix_used]['clip'][clean_key] = tensor.to(device)
        
        del full_weights
        print("[OPTIMIZATION] Caching complete.")
        print("="*50 + "\n")

        print("[PRE-COMPUTE] Preparing dynamic conditionings using GPU-cached LoRAs...")
        clip_early = clip.clone()
        if lora_cache_gpu[prefix_early]['clip']:
            clip_early.add_patches(lora_cache_gpu[prefix_early]['clip'], 1.0)
        positive_early = self.re_encode_prompt(clip_early, positive_prompt)
        negative_early = self.re_encode_prompt(clip_early, negative_prompt)
        del clip_early
        
        clip_late = clip.clone()
        if lora_cache_gpu[prefix_late]['clip']:
            clip_late.add_patches(lora_cache_gpu[prefix_late]['clip'], 1.0)
        positive_late = self.re_encode_prompt(clip_late, positive_prompt)
        negative_late = self.re_encode_prompt(clip_late, negative_prompt)
        del clip_late
        
        print("[PRE-COMPUTE] All conditionings computed.")
        print("="*50 + "\n")

        unet = model.model.diffusion_model
        original_forward = unet.forward
        
        current_active_prefix = None
        last_applied_patches = None

        def patched_forward(x, timesteps=None, context=None, **kwargs):
            nonlocal current_active_prefix, last_applied_patches
            
            hs = []
            t_emb = timestep_embedding(timesteps, unet.model_channels, repeat_only=False).to(device, dtype=unet_dtype)
            emb = unet.time_embed(t_emb)
            h = x.to(unet_dtype)
            uncond_chunk, cond_chunk = context.chunk(2)

            for i, module in enumerate(unet.input_blocks):
                block_id = 1 + i
                required_prefix = prefix_late if block_id > switch_at_block else prefix_early
                
                if required_prefix != current_active_prefix:
                    if last_applied_patches: model.add_patches(last_applied_patches, -1.0)
                    last_applied_patches = lora_cache_gpu[required_prefix]['unet']
                    if last_applied_patches: model.add_patches(last_applied_patches, 1.0)
                    current_active_prefix = required_prefix
                
                pos_cond = positive_late if required_prefix == prefix_late else positive_early
                h = module(h, emb, torch.cat([uncond_chunk, pos_cond[0][0].to(device, dtype=unet_dtype)]))
                hs.append(h)

            block_id = 13
            required_prefix = prefix_late if block_id > switch_at_block else prefix_early
            if required_prefix != current_active_prefix:
                if last_applied_patches: model.add_patches(last_applied_patches, -1.0)
                last_applied_patches = lora_cache_gpu[required_prefix]['unet']
                if last_applied_patches: model.add_patches(last_applied_patches, 1.0)
                current_active_prefix = required_prefix

            pos_cond = positive_late if required_prefix == prefix_late else positive_early
            h = unet.middle_block(h, emb, torch.cat([uncond_chunk, pos_cond[0][0].to(device, dtype=unet_dtype)]))
            
            for i, module in enumerate(unet.output_blocks):
                block_id = 14 + i
                required_prefix = prefix_late if block_id > switch_at_block else prefix_early
                if required_prefix != current_active_prefix:
                    if last_applied_patches: model.add_patches(last_applied_patches, -1.0)
                    last_applied_patches = lora_cache_gpu[required_prefix]['unet']
                    if last_applied_patches: model.add_patches(last_applied_patches, 1.0)
                    current_active_prefix = required_prefix
                
                if hs:
                    skip_connection = hs.pop()
                    if h.shape[-2:] != skip_connection.shape[-2:]:
                        h = F.interpolate(h, size=skip_connection.shape[-2:], mode="bilinear", antialias=False)
                    h = torch.cat([h, skip_connection], dim=1)
                
                pos_cond = positive_late if required_prefix == prefix_late else positive_early
                h = module(h, emb, torch.cat([uncond_chunk, pos_cond[0][0].to(device, dtype=unet_dtype)]))
            
            return unet.out(h)

        print("[SAMPLING] Overriding UNet forward pass and starting sampling...")
        unet.forward = patched_forward
        
        pbar = comfy.utils.ProgressBar(steps)
        def callback(step, x0, x, total_steps):
            if step == 0: print(f"[SAMPLING] First step initiated on device: {x.device}.")
            pbar.update(1)
        
        output_latent = None
        try:
            sampler = comfy.samplers.KSampler(model, steps=steps, device=device, sampler=sampler_name, scheduler=scheduler, denoise=1.0, model_options={})
            noise = comfy.sample.prepare_noise(latent_image["samples"], noise_seed)
            
            samples_out = sampler.sample(noise, positive_early, negative_early, cfg=cfg, latent_image=latent_image["samples"],
                                         start_step=0, last_step=steps, force_full_denoise=False, denoise_mask=None,
                                         callback=callback, disable_pbar=True, seed=noise_seed)

            if isinstance(samples_out, torch.Tensor):
                output_latent = {"samples": samples_out}
                print("\n[SAMPLING] Sampling finished successfully.")
            else:
                output_latent = latent_image
        except Exception as e:
            print(f"\n[ERROR] An error occurred during sampling."); traceback.print_exc()
            output_latent = latent_image
        finally:
            print("[CLEANUP] Restoring original model state.")
            # A takarítás itt, a legvégén történik, ahol kell
            if last_applied_patches:
                try: model.add_patches(last_applied_patches, -1.0)
                except: pass
            unet.forward = original_forward
            print("="*50)
            
        return (output_latent,)

NODE_CLASS_MAPPINGS = { "FullyDynamicBlockAwareSampler": FullyDynamicBlockAwareSampler }
NODE_DISPLAY_NAME_MAPPINGS = { "FullyDynamicBlockAwareSampler": "Fully Dynamic Sampler (Stateful)" }
