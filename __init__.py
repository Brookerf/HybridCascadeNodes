# === Tiszta, Telepítő-mentes Betöltő __init__.py Kód ===
# Ez a fájl felelős az összes custom node betöltéséért a ComfyUI számára.
# Eltávolítva az automatikus függőség-telepítő a letisztultabb működés érdekében.

print("--- ComfyUI Custom Nodes Rendszer Betöltése ---")

# 1. Importáljuk az ÖSSZES node-ot tartalmazó Python fájlt a mappából
#    Minden .py fájlnak, ami node-ot tartalmaz, itt kell szerepelnie.
from . import unified_loader
from . import dynamic_sampler
from . import HybridCascadeNodes
from . import cyclic_sampler
from . import block_aware_sampler
from . import cyclic_upscaler
from . import comfy_character_nodes
from . import adaptive_fuser
from . import adp
from . import sdxl_neuro_director  # <-- NEURO RENDSZER 1. RÉSZ: Az "Atlas"
from . import nmpp                 # <-- NEURO RENDSZER 2. RÉSZ: Az "Director"

# 2. Létrehozzuk az üres gyűjtő-szótárakat, amiket a ComfyUI olvasni fog
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# 3. Biztonságosan, sorban hozzáadjuk az összes node-ot az összes fájlból.
#    A try-except blokkok biztosítják, hogy ha egy fájl hibás, a többi még betöltődhessen.

# Belső, kódbbeli nevek hozzáadása (NODE_CLASS_MAPPINGS)
try: NODE_CLASS_MAPPINGS.update(unified_loader.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: unified_loader.py ({e})")
try: NODE_CLASS_MAPPINGS.update(dynamic_sampler.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: dynamic_sampler.py ({e})")
try: NODE_CLASS_MAPPINGS.update(HybridCascadeNodes.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: HybridCascadeNodes.py ({e})")
try: NODE_CLASS_MAPPINGS.update(cyclic_sampler.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: cyclic_sampler.py ({e})")
try: NODE_CLASS_MAPPINGS.update(block_aware_sampler.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: block_aware_sampler.py ({e})")
try: NODE_CLASS_MAPPINGS.update(cyclic_upscaler.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: cyclic_upscaler.py ({e})")
try: NODE_CLASS_MAPPINGS.update(comfy_character_nodes.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: comfy_character_nodes.py ({e})")
try: NODE_CLASS_MAPPINGS.update(adaptive_fuser.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: adaptive_fuser.py ({e})")
try: NODE_CLASS_MAPPINGS.update(adp.NODE_CLASS_MAPPINGS)
except Exception as e: print(f"HIBA: Node betöltése sikertelen: adp.py ({e})")
try: NODE_CLASS_MAPPINGS.update(sdxl_neuro_director.NODE_CLASS_MAPPINGS) # <-- NEURO RENDSZER 1.
except Exception as e: print(f"HIBA: Node betöltése sikertelen: sdxl_neuro_director.py ({e})")
try: NODE_CLASS_MAPPINGS.update(nmpp.NODE_CLASS_MAPPINGS)                 # <-- NEURO RENDSZER 2.
except Exception as e: print(f"HIBA: Node betöltése sikertelen: nmpp.py ({e})")

# Felhasználó által látott, menüben megjelenő nevek hozzáadása (NODE_DISPLAY_NAME_MAPPINGS)
try: NODE_DISPLAY_NAME_MAPPINGS.update(unified_loader.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: unified_loader.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(dynamic_sampler.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: dynamic_sampler.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(HybridCascadeNodes.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: HybridCascadeNodes.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(cyclic_sampler.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: cyclic_sampler.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(block_aware_sampler.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: block_aware_sampler.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(cyclic_upscaler.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: cyclic_upscaler.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(comfy_character_nodes.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: comfy_character_nodes.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(adaptive_fuser.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: adaptive_fuser.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(adp.NODE_DISPLAY_NAME_MAPPINGS)
except Exception as e: print(f"HIBA: Név betöltése sikertelen: adp.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(sdxl_neuro_director.NODE_DISPLAY_NAME_MAPPINGS) # <-- NEURO RENDSZER 1.
except Exception as e: print(f"HIBA: Név betöltése sikertelen: sdxl_neuro_director.py ({e})")
try: NODE_DISPLAY_NAME_MAPPINGS.update(nmpp.NODE_DISPLAY_NAME_MAPPINGS)                 # <-- NEURO RENDSZER 2.
except Exception as e: print(f"HIBA: Név betöltése sikertelen: nmpp.py ({e})")

# 4. Standard rész, ami elérhetővé teszi a szótárakat a ComfyUI számára
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

print(f"--- Sikeresen betöltve {len(NODE_CLASS_MAPPINGS)} egyedi node osztály ---")