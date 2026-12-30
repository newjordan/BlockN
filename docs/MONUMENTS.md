# Global Monuments — P1 Green Phosphor Wireframe Index

Multi-track architectural expansion of BlockN spanning global stone, brick, rammed-earth, rock-cut, concrete, and timber carpentry traditions across six continents. Every plate, contact sheet, and animation below is rendered directly from real compiled BlockN 3D geometry using BlockN's official headless P1 green phosphor hidden-line renderer (`core.architecture.phosphor`: `#000000` canvas, `#00ff41` bright feature edges, `#0d4f21` interior tessellation edges, `#002409` XZ floor grid).

- **Architecture modules in `core/architecture/`:** `1932`
- **Indexed timber monument streams (`core.architecture.timber_monuments.STREAMS`):** `1038`
- **Indexed world landmark registries (`200` watertight monuments across 5 standalone registries):** `neon_cathedral_monuments` (37), `neon_citadel_monuments` (37), `neon_jp_monuments` (44), `neon_stone_monuments` (40), `neon_timber_monuments` (42)
- **Synced source revisions:** stone `f5a28f9` · timber `54a1662`
- **Namespace resolution:** Timber modules colliding with stone slugs are published cleanly under prefixed names (`funduq` -> `timber_funduq`, `tersane` -> `timber_tersane`).


![Sixteen global monuments rendered in P1 green phosphor wireframe](../public/monuments_phosphor_sheet.png)

## Quickstart & Headless P1 Phosphor Rendering

```python
from core.architecture.phosphor import render_phosphor_plate, render_phosphor_view
from core.architecture.timber_monuments import STREAMS, builder as timber_builder
from core.architecture.neon_citadel_monuments import builder as citadel_builder
from core.architecture.neon_cathedral_monuments import builder as cathedral_builder
from core.architecture.neon_jp_monuments import builder as jp_builder
from core.architecture.neon_stone_monuments import builder as world_stone_builder
from core.architecture.neon_timber_monuments import builder as world_timber_builder
from core.architecture.ur_ziggurat import build as build_ur_ziggurat

duomo = cathedral_builder("duomo_firenze")()       # Brunelleschi double-shell cupola
himeji = jp_builder("himeji_shirasagi")()          # 30,153-member linked Japanese keep
ur = build_ur_ziggurat()                           # 29,232-brick Neo-Sumerian ziggurat
qiniandian = timber_builder("qiniandian")()        # triple-eave circular dougong rotunda

# Render an official 4-panel hidden-line P1 green phosphor technical plate (no GUI required)
render_phosphor_plate(duomo, "FLORENCE DUOMO", "1436 · Brunelleschi cupola", "duomo.png")
```

```sh
# Regenerate all 16 phosphor technical plates, 4x4 contact sheet, and animated wireframe GIF
python scripts/render_monuments_phosphor_assets.py --all --workers 8

# Build registered historic architects via the BlockN CLI
python -m blockn make norman-shell-keep --seed 13 --bundle builds/shell-keep
python -m blockn make chinese-palace-hall --seed 5 --bundle builds/palace
python -m blockn make stave-church --seed 7 --bundle builds/stave
```

Recent timber monument streams: `oji_kitsune`, `akashi_tsuki`, `paro_tsechu`, `sado_maki`, `chichibu_yoru`, `sagardotegi`, `tottori_ame`, `roros_vinter`, `uji_hatsu`, `bucovina`, `kurama_hi`, `gauja_song`, `tokushima_fly`, `podhale_zima`, `echizen_su`, `ripolles`, `awa_sukumo`, `emmental`, `dazaifu_ume`, `szekely`, `suo_noh`, `pagaruyung`, `negoro`, `stave`.

## P1 Green Phosphor Technical Plates (Isometric · Elevation · Axial Section · Detail)

### Château de Chambord — Double-Helix Renaissance Keep

![Château de Chambord — Double-Helix Renaissance Keep](../docs/monuments/chambord-helix.png)

### Florence Duomo — Brunelleschi Double-Shell Cupola

![Florence Duomo — Brunelleschi Double-Shell Cupola](../docs/monuments/florence-duomo.png)

### Himeji Shirasagi-jō — Linked Renritsu-Shiki Timber Keep

![Himeji Shirasagi-jō — Linked Renritsu-Shiki Timber Keep](../docs/monuments/himeji-shirasagi.png)

### Hagia Sophia — 40-Window Pendentive Basilica

![Hagia Sophia — 40-Window Pendentive Basilica](../docs/monuments/hagia-sophia.png)

### Roman Pantheon — Coffered Concrete Oculus Rotunda

![Roman Pantheon — Coffered Concrete Oculus Rotunda](../docs/monuments/roman-pantheon.png)

### Kizhi Pogost — 22-Dome Northern Russian Log Cathedral

![Kizhi Pogost — 22-Dome Northern Russian Log Cathedral](../docs/monuments/kizhi-pogost.png)

### Angkor Wat — Khmer Quincunx Temple-Mountain

![Angkor Wat — Khmer Quincunx Temple-Mountain](../docs/monuments/angkor-quincunx.png)

### Beijing Qiniandian — Triple-Eave Circular Dougong Rotunda

![Beijing Qiniandian — Triple-Eave Circular Dougong Rotunda](../docs/monuments/qiniandian-prayer-hall.png)

### Great Ziggurat of Ur — Neo-Sumerian Stepped Brick Sanctuary

![Great Ziggurat of Ur — Neo-Sumerian Stepped Brick Sanctuary](../docs/monuments/ur-ziggurat.png)

### Great Zimbabwe — Dry-Laid Curved Granite Enclosure & Conical Tower

![Great Zimbabwe — Dry-Laid Curved Granite Enclosure & Conical Tower](../docs/monuments/great-zimbabwe.png)

### Rani ki Vav — Seven-Storey Subterranean Carved Stepwell (Patan)

![Rani ki Vav — Seven-Storey Subterranean Carved Stepwell (Patan)](../docs/monuments/rani-ki-vav.png)

### Palenque Temple of the Inscriptions — Classic Maya Stepped Pyramid

![Palenque Temple of the Inscriptions — Classic Maya Stepped Pyramid](../docs/monuments/palenque-inscripciones.png)

### Inka Saqsaywaman — Cyclopean Polygonal Sawtooth Bastion

![Inka Saqsaywaman — Cyclopean Polygonal Sawtooth Bastion](../docs/monuments/sacsayhuaman-bastion.png)

### Gwoździec Wooden Synagogue — Suspended Octagonal Timber Cupola

![Gwoździec Wooden Synagogue — Suspended Octagonal Timber Cupola](../docs/monuments/gwozdziec-synagogue.png)

### Kaifeng Hongqiao — Song Reciprocal Woven-Beam Rainbow Bridge

![Kaifeng Hongqiao — Song Reciprocal Woven-Beam Rainbow Bridge](../docs/monuments/kaifeng-hongqiao.png)

### Palazzetto dello Sport — Nervi Precast Ferrocement Ribbed Shell

![Palazzetto dello Sport — Nervi Precast Ferrocement Ribbed Shell](../docs/monuments/rome-palazzetto.png)

