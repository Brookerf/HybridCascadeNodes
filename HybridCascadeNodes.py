import comfy.sd
import comfy.utils
import folder_paths
import torch
import re
import os
import json

# --- KATEGÓRIA NÉV BEÁLLÍTÁSA ---
CATEGORY = "EngineWorks"

# ==================================================================================================
# === ARTISAN ENGINE (UNIFIED HYBRID LOADER) =======================================================
# ==================================================================================================
# (Ez a rész változatlan maradt)
def get_block_index(key: str) -> int:
    if "time_embed" in key: return 0;
    if "middle_block" in key: return 13;
    m = re.search(r"_(input|output)_blocks_(\d+)_", key)
    if m: return 1 + int(m.group(2)) + (13 if m.group(1) == "output" else 0)
    return -1
class UnifiedHybridLoader:
    @classmethod
    def INPUT_TYPES(s): return {"required": {"ckpt_name": (folder_paths.get_filename_list("checkpoints"),),"Engine_Strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),"strength_base": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05, "label": "Strength (Base)"}),"strength_in": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05, "label": "Strength (Input Blocks)"}),"strength_mid": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05, "label": "Strength (Middle Block)"}),"strength_out": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 4.0, "step": 0.05, "label": "Strength (Output Blocks)"}),}}
    RETURN_TYPES, RETURN_NAMES, FUNCTION = (("MODEL", "CLIP", "VAE", "STRING"), ("MODEL", "CLIP", "VAE", "APPLIED_LORAS_REPORT"), "load_and_apply_all_hybrids")
    def load_and_apply_all_hybrids(self, ckpt_name, Engine_Strength, strength_base, strength_in, strength_mid, strength_out):
        checkpoint_path = folder_paths.get_full_path("checkpoints", ckpt_name); model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(checkpoint_path, output_vae=True, output_clip=True); full_weights = comfy.utils.load_torch_file(checkpoint_path, safe_load=True)
        found_prefixes = {key.split('/')[0] for key in full_weights.keys() if "/" in key and ("lora_unet" in key or "lora_te" in key)}; sorted_prefixes = sorted(list(found_prefixes))
        report = ", ".join(sorted_prefixes) or "No embedded LoRAs found."
        if not sorted_prefixes or Engine_Strength == 0:
            if Engine_Strength == 0: print(f"[{self.__class__.__name__}] Engine Strength is 0, returning base model.")
            return (model, clip, vae, report)
        weights = [strength_base, *[strength_in] * 12, strength_mid, *[strength_out] * 12]
        successful_applications = []
        for prefix in sorted_prefixes:
            lora_prefix_slashed = prefix + '/'; lora_patches = {key.removeprefix(lora_prefix_slashed): tensor for key, tensor in full_weights.items() if key.startswith(lora_prefix_slashed)}
            if not lora_patches: continue
            print(f"[{self.__class__.__name__}] Extracted {len(lora_patches)} weights for '{prefix}' LoRA. Applying...")
            weighted_patches = {}
            for key, tensor in lora_patches.items():
                patch_strength = Engine_Strength
                if key.startswith("lora_unet_"):
                    block_idx = get_block_index(key)
                    if block_idx != -1: patch_strength *= weights[block_idx]
                weighted_patches[key] = tensor * patch_strength
            model, clip = comfy.sd.load_lora_for_models(model, clip, weighted_patches, 1.0, 1.0)
            successful_applications.append(f"{prefix} ({len(lora_patches)} patches)")
        final_report_string = ", ".join(successful_applications) or "No LoRAs were applied."
        print(f"[{self.__class__.__name__}] Finished. Report: {final_report_string}")
        return (model, clip, vae, final_report_string)

# ==================================================================================================
# === VÉGSŐ, MODULÁRIS PROMPT STYLER RENDSZER =======================================================
# ==================================================================================================
def load_score_data():
    try:
        json_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "scores.json")
        with open(json_path, 'r', encoding='utf-8') as f: return json.load(f)
    except Exception as e:
        print(f"[Prompt Styler] WARNING: Could not load 'scores.json'. Error: {e}")
        return {}

SCORE_DATA = load_score_data()
PROMPT_STYLER_CATEGORY = f"{CATEGORY}/Prompt Stylers"

class PromptStyler:
    FILTER_PREFIX = ""
    @classmethod
    def INPUT_TYPES(cls):
        # A JSON-ból kiszűrjük a releváns kulcsokat és létrehozzuk a dropdown listát
        score_list = ["--- Off ---"] + [key for key in sorted(SCORE_DATA.keys()) if key.startswith(cls.FILTER_PREFIX)]
        
        inputs = {"required": {"text": ("STRING", {"multiline": True, "default": ""})}}
        # Létrehozunk 4 slotot
        for i in range(1, 5):
            inputs["required"][f"slot_{i}"] = (score_list,)
            inputs["required"][f"weight_{i}"] = ("FLOAT", {"default": 1.0, "min": -2.0, "max": 3.0, "step": 0.05})
        return inputs

    RETURN_TYPES, FUNCTION = (("STRING",), "apply_style"); CATEGORY = PROMPT_STYLER_CATEGORY
    def apply_style(self, text, **kwargs):
        base_text = text.strip()
        style_parts = []
        
        for i in range(1, 5):
            key = kwargs.get(f"slot_{i}")
            if key != "--- Off ---" and key in SCORE_DATA:
                weight = kwargs.get(f"weight_{i}", 1.0)
                tags = SCORE_DATA[key]
                style_parts.append(f"({tags}:{weight:.2f})")
        
        final_parts = [part for part in [base_text] + style_parts if part]
        final_text = ", ".join(final_parts)
        return (final_text,)

# --- A KÜLÖNBÖZŐ STYLER NODE-OK DEFINÍCIÓJA ---
class Styler_Quality(PromptStyler): FILTER_PREFIX = "quality"
class Styler_Style(PromptStyler): FILTER_PREFIX = "style"
class Styler_Shot(PromptStyler): FILTER_PREFIX = "shot"
class Styler_Lighting(PromptStyler): FILTER_PREFIX = "light"
class Styler_Emotion(PromptStyler): FILTER_PREFIX = "emotion"
class Styler_Anatomy(PromptStyler): FILTER_PREFIX = "fix"
class Styler_Color(PromptStyler): FILTER_PREFIX = "color"
class Styler_Negative(PromptStyler): FILTER_PREFIX = "neg"

# === NODE REGISZTRÁCIÓ ===
NODE_CLASS_MAPPINGS = {
    "UnifiedHybridLoader": UnifiedHybridLoader,
    "Styler_Quality": Styler_Quality,
    "Styler_Style": Styler_Style,
    "Styler_Shot": Styler_Shot,
    "Styler_Lighting": Styler_Lighting,
    "Styler_Emotion": Styler_Emotion,
    "Styler_Anatomy": Styler_Anatomy,
    "Styler_Color": Styler_Color,
    "Styler_Negative": Styler_Negative,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "UnifiedHybridLoader": "Artisan Engine",
    "Styler_Quality": "Styler: Quality",
    "Styler_Style": "Styler: Style",
    "Styler_Shot": "Styler: Shot & Camera",
    "Styler_Lighting": "Styler: Lighting",
    "Styler_Emotion": "Styler: Emotions",
    "Styler_Anatomy": "Styler: Anatomy Fixes",
    "Styler_Color": "Styler: Colors",
    "Styler_Negative": "Styler: Negative Fixes",
}