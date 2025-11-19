# === Tiszta, Telepítő-mentes Betöltő __init__.py Kód ===
# Ez a fájl felelős az összes custom node betöltéséért a ComfyUI számára.
# Eltávolítva az automatikus függőség-telepítő a letisztultabb működés érdekében.

print("--- ComfyUI Custom Nodes Rendszer Betöltése ---")

# 1. Importáljuk az ÖSSZES node-ot tartalmazó Python fájlt a mappából
#    Minden .py fájlnak, ami node-ot tartalmaz, itt kell szerepelnie.
from . import dynamic_sampler
from . import HybridCascadeNodes
from . import cyclic_sampler
from . import block_aware_sampler
from . import cyclic_upscaler
from . import adaptive_fuser
from . import adp

# 2. Létrehozzuk az üres gyűjtő-szótárakat, amiket a ComfyUI olvasni fog
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# 3. Biztonságosan, sorban hozzáadjuk az összes node-ot az összes fájlból.
#    A try-except blokkok biztosítják, hogy ha egy fájl hibás, a többi még betöltődhessen.

# Belső, kódbbeli nevek hozzáadása (NODE_CLASS_MAPPINGS)
try: NODE_CLASS_MAPPINGS.update(dynamic_sampler.NODE_CLASS_MAPPINGS)
except: print("HIBA: Node-ok betöltése sikertelen: dynamic_sampler.py")
try: NODE_CLASS_MAPPINGS.update(HybridCascadeNodes.NODE_CLASS_MAPPINGS)
except: print("HIBA: Node-ok betöltése sikertelen: HybridCascadeNodes.py")
try: NODE_CLASS_MAPPINGS.update(cyclic_sampler.NODE_CLASS_MAPPINGS)
except: print("HIBA: Node-ok betöltése sikertelen: cyclic_sampler.py")
try: NODE_CLASS_MAPPINGS.update(block_aware_sampler.NODE_CLASS_MAPPINGS)
except: print("HIBA: Node-ok betöltése sikertelen: block_aware_sampler.py")
try: NODE_CLASS_MAPPINGS.update(cyclic_upscaler.NODE_CLASS_MAPPINGS)
except: print("HIBA: Node-ok betöltése sikertelen: cyclic_upscaler.py")
try: NODE_CLASS_MAPPINGS.update(adaptive_fuser.NODE_CLASS_MAPPINGS)
except: print("HIBA: Node-ok betöltése sikertelen: adaptive_fuser.py")
try: NODE_CLASS_MAPPINGS.update(adp.NODE_CLASS_MAPPINGS)
except: print("HIBA: Node-ok betöltése sikertelen: adp.py")

# Felhasználó által látott, menüben megjelenő nevek hozzáadása (NODE_DISPLAY_NAME_MAPPINGS)
try: NODE_DISPLAY_NAME_MAPPINGS.update(dynamic_sampler.NODE_DISPLAY_NAME_MAPPINGS)
except: print("HIBA: Megjelenítendő nevek betöltése sikertelen: dynamic_sampler.py")
try: NODE_DISPLAY_NAME_MAPPINGS.update(HybridCascadeNodes.NODE_DISPLAY_NAME_MAPPINGS)
except: print("HIBA: Megjelenítendő nevek betöltése sikertelen: HybridCascadeNodes.py")
try: NODE_DISPLAY_NAME_MAPPINGS.update(cyclic_sampler.NODE_DISPLAY_NAME_MAPPINGS)
except: print("HIBA: Megjelenítendő nevek betöltése sikertelen: cyclic_sampler.py")
try: NODE_DISPLAY_NAME_MAPPINGS.update(block_aware_sampler.NODE_DISPLAY_NAME_MAPPINGS)
except: print("HIBA: Megjelenítendő nevek betöltése sikertelen: block_aware_sampler.py")
try: NODE_DISPLAY_NAME_MAPPINGS.update(cyclic_upscaler.NODE_DISPLAY_NAME_MAPPINGS)
except: print("HIBA: Megjelenítendő nevek betöltése sikertelen: cyclic_upscaler.py")
try: NODE_DISPLAY_NAME_MAPPINGS.update(adaptive_fuser.NODE_DISPLAY_NAME_MAPPINGS)
except: print("HIBA: Megjelenítendő nevek betöltése sikertelen: adaptive_fuser.py")
try: NODE_DISPLAY_NAME_MAPPINGS.update(adp.NODE_DISPLAY_NAME_MAPPINGS)
except: print("HIBA: Megjelenítendő nevek betöltése sikertelen: adp.py")

# 4. Standard rész, ami elérhetővé teszi a szótárakat a ComfyUI számára
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

print(f"--- Sikeresen betöltve {len(NODE_CLASS_MAPPINGS)} node ---")
