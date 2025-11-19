import comfy.sd
import comfy.utils
import folder_paths
import torch
import re

def get_block_index(key: str) -> int:
    """Block index számítás UNet LoRA-khoz."""
    if "time_embed" in key: return 0
    if "middle_block" in key: return 13
    block_match = re.search(r"_(input_blocks|output_blocks)_(\d+)_", key)
    if block_match:
        block_type, block_num_str = block_match.groups()
        block_num = int(block_num_str)
        if block_type == "input_blocks": return 1 + block_num
        elif block_type == "output_blocks": return 14 + block_num
    return -1

class ArtisanEngineMultiModel:
    """
    🏭 ARTISAN ENGINE (v1.4 - Eredeti Struktúrával Javítva)
    - JAVÍTVA: A LoRA-k rásütése le van tiltva, a dinamikus sampler kezeli őket.
    - JAVÍTVA: A UNET_BUNDLE most már a LoRA-kat is tartalmazza, típus-címkével.
    """
    
    @classmethod
    def INPUT_TYPES(s):
        # Az eredeti bemenetek megmaradnak, de a funkciójuk megváltozott.
        return {
            "required": { 
                "ckpt_name": (folder_paths.get_filename_list("checkpoints"), ),
                "Engine_Strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "strength_base": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05}),
                "strength_in": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05}),
                "strength_mid": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05}),
                "strength_out": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "*", "*", "STRING") 
    RETURN_NAMES = ("MODEL", "CLIP", "VAE", "CLIP_BUNDLE", "UNET_BUNDLE", "REPORT")
    
    FUNCTION = "load_container"
    CATEGORY = "Neuro/Engine"

    def manual_clip_from_weights(self, base_clip, prefix_weights):
        try:
            import copy
            new_clip = copy.deepcopy(base_clip)
            if hasattr(new_clip.cond_stage_model, 'clip_l'):
                base_emb = new_clip.cond_stage_model.clip_l.transformer.text_model.embeddings.token_embedding
                for key, tensor in prefix_weights.items():
                    if 'token_embedding.weight' in key:
                        base_emb.weight.data = tensor.clone().to(base_emb.weight.device)
                        return new_clip
            return base_clip
        except Exception as e:
            print(f"         ⚠️  Manual CLIP failed: {e}")
            return base_clip

    def load_container(self, ckpt_name, Engine_Strength, strength_base, strength_in, strength_mid, strength_out):
        print("\n" + "="*50)
        print("🏭 ARTISAN ENGINE (v1.4 - Eredeti Struktúrával Javítva)")
        print("="*50 + "\n")
        
        checkpoint_path = folder_paths.get_full_path("checkpoints", ckpt_name)
        model_base, clip_base, vae, _ = comfy.sd.load_checkpoint_guess_config(checkpoint_path, output_vae=True, output_clip=True)
        full_weights = comfy.utils.load_torch_file(checkpoint_path, safe_load=True)
        
        all_prefixes = sorted(list(set(key.split('/')[0] for key in full_weights.keys() if "/" in key)))
        print(f"   🔍 Felderített prefix-ek: {all_prefixes if all_prefixes else 'Nincs'}")
        
        prefix_analysis = {}
        for prefix in all_prefixes:
            prefix_slash = prefix + '/'
            prefix_analysis[prefix] = {
                'clip_count': len([k for k in full_weights if k.startswith(prefix_slash) and ('cond_stage_model' in k)]),
                'unet_count': len([k for k in full_weights if k.startswith(prefix_slash) and 'model.diffusion_model.' in k]),
                'lora_count': len([k for k in full_weights if k.startswith(prefix_slash) and "lora_unet_" in k])
            }
            print(f"\n      📊 {prefix}:")
            print(f"         CLIP: {prefix_analysis[prefix]['clip_count']} kulcs, UNet: {prefix_analysis[prefix]['unet_count']} kulcs, LoRA: {prefix_analysis[prefix]['lora_count']} kulcs")

        print()
        
        clip_bundle = {"BASE": clip_base}
        print("🎨 CLIP BUNDLE ÉPÍTÉSE:")
        for prefix in all_prefixes:
            if prefix_analysis[prefix]['clip_count'] > 0:
                prefix_clip_weights = {key.removeprefix(prefix + '/'): tensor for key, tensor in full_weights.items() if key.startswith(prefix + '/') and 'cond_stage_model' in key}
                clip_bundle[prefix] = self.manual_clip_from_weights(base_clip, prefix_clip_weights)
            else:
                clip_bundle[prefix] = clip_base
        print(f"   📦 CLIP_BUNDLE Kész: {list(clip_bundle.keys())}")
        
        # --- JAVÍTOTT UNET BUNDLE LOGIKA ---
        unet_bundle = {}
        report_items = []
        print("\n🔩 KOMPONENS BUNDLE ÉPÍTÉSE (UNET_BUNDLE):")
        for prefix in all_prefixes:
            analysis = prefix_analysis[prefix]
            component_data = {key.removeprefix(prefix + '/'): tensor for key, tensor in full_weights.items() if key.startswith(prefix + '/')}
            parts = []
            
            # A teljes UNet-nek elsőbbsége van
            if analysis['unet_count'] > 0:
                unet_bundle[prefix] = {"weights": component_data, "type": "unet"}
                print(f"   ✓ {prefix}: Teljes UNet ({analysis['unet_count']} kulcs) csomagolva.")
                parts.append(f"{analysis['unet_count']} UNet")
            elif analysis['lora_count'] > 0:
                unet_bundle[prefix] = {"weights": component_data, "type": "lora"}
                print(f"   ✓ {prefix}: LoRA ({analysis['lora_count']} patch) csomagolva.")
                parts.append(f"{analysis['lora_count']} LoRA")
            
            if analysis['clip_count'] > 0: parts.append(f"{analysis['clip_count']} CLIP")
            if parts: report_items.append(f"{prefix} ({', '.join(parts)})")

        print(f"   📦 UNET_BUNDLE Kész: {list(unet_bundle.keys())}")
        print()
        
        # --- JAVÍTÁS: A LORA ALKALMAZÁS MOST MÁR KIHAGYVA ---
        # A modell módosítását a dinamikus sampler végzi el a generálás során.
        # A kimeneti modell a tiszta, eredeti alapmodell lesz.
        model_final = model_base
        clip_final = clip_base
        
        # Az eredeti kódrészletet egy if False blokkba helyezzük, hogy megmaradjon, de ne fusson le.
        if False: # EZ A SZEKCIÓ SZÁNDÉKOSAN VAN LETILTVA
            print("🔧 LoRA ALKALMAZÁS (ha vannak):")
            lora_applied_count = 0
            weights = [strength_base, *[strength_in] * 12, strength_mid, *[strength_out] * 12]
            
            for prefix in all_prefixes:
                if prefix_analysis[prefix]['lora_count'] == 0: continue
                lora_applied_count += 1
                lora_prefix_slashed = prefix + '/'
                lora_patches = {key.removeprefix(lora_prefix_slashed): tensor for key, tensor in full_weights.items() if key.startswith(lora_prefix_slashed) and ("lora_unet_" in key or "lora_te_" in key)}
                weighted_patches = {}
                for key, tensor in lora_patches.items():
                    patch_strength = Engine_Strength
                    if key.startswith("lora_unet_"):
                        block_idx = get_block_index(key)
                        if block_idx != -1: patch_strength *= weights[block_idx]
                    weighted_patches[key] = tensor * patch_strength
                model_final, clip_final = comfy.sd.load_lora_for_models(model_final, clip_final, weighted_patches, 1.0, 1.0)
                print(f"   ✓ {prefix}: {len(lora_patches)} patches")
            
            if lora_applied_count == 0: print("   (Nincs alkalmazható LoRA patch)")
            print()
        else:
            print("⚠️ FIGYELEM: A LoRA-k rásütése ebben a node-ban le van tiltva.")
            print("   A dinamikus fúziós sampler fogja kezelni a keverést.")
            print("   Az 'Engine_Strength' és 'strength_*' beállítások itt hatástalanok.\n")
            
        report = ", ".join(report_items) if report_items else "Nincs embedded komponens"
        print(f"📊 RIPORT: {report}")
        print("\n✅ ARTISAN ENGINE KÉSZ!")
        print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
        
        return (model_final, clip_final, vae, clip_bundle, unet_bundle, report)

NODE_CLASS_MAPPINGS = { "ArtisanEngineMultiModel": ArtisanEngineMultiModel }
NODE_DISPLAY_NAME_MAPPINGS = { "ArtisanEngineMultiModel": "🏭 Artisan Engine (Multi-Model)" }