# Monumental Stone & Timber Collection

Continuous multi-track architectural expansion of BlockN combining monumental stone masonry (castles, citadels, Gothic & Renaissance cathedrals, Byzantine/Ottoman/Andalusi vaulted complexes, and world stone landmarks) with monumental timber & Japanese/world carpentry (multi-storey keeps, `garan` temple precincts, `kigumi` joinery assemblies, and global wood cathedrals, palaces, bridges, and theatres).

- **Total architecture modules in `core/architecture/`:** `1505`
- **Indexed timber monument streams (`core.architecture.timber_monuments.STREAMS`):** `699`
- **Indexed Neon monumental collections (`200` watertight monuments across 5 standalone registries):** `neon_cathedral_monuments` (37), `neon_citadel_monuments` (37), `neon_jp_monuments` (44), `neon_stone_monuments` (40), `neon_timber_monuments` (42)
- **Synced source revisions:** stone `d86ab2a` · timber `dcd0b3e`
- **Namespace resolution:** Timber modules colliding with stone slugs are published cleanly under prefixed names (`funduq` -> `timber_funduq`, `tersane` -> `timber_tersane`).


## Quickstart

```python
from core.architecture.timber_monuments import STREAMS, builder
from core.architecture.neon_citadel_monuments import builder as citadel_builder
from core.architecture.neon_cathedral_monuments import builder as cathedral_builder
from core.architecture.neon_jp_monuments import builder as jp_builder
from core.architecture.neon_stone_monuments import builder as world_stone_builder
from core.architecture.neon_timber_monuments import builder as world_timber_builder

members = builder("qiniandian")()                 # (role, trimesh.Trimesh) pairs
chambord = citadel_builder("chambord")()          # double-helix Renaissance keep
duomo = cathedral_builder("duomo_firenze")()      # Brunelleschi double-shell dome
himeji = jp_builder("himeji_shirasagi")()         # 30k-member linked Japanese keep
sophia = world_stone_builder("hagia_sophia")()    # 40-window pendentive basilica
kizhi = world_timber_builder("kizhi_pogost")()    # 22-dome Russian log cathedral
```

```sh
# Build any registered historic stone or timber architect via the BlockN CLI
python -m blockn make norman-shell-keep --seed 13 --bundle builds/shell-keep
python -m blockn make chinese-palace-hall --seed 5 --bundle builds/palace
python -m blockn make stave-church --seed 7 --bundle builds/stave
```

Recent timber monument streams: `oji_kitsune`, `akashi_tsuki`, `paro_tsechu`, `sado_maki`, `chichibu_yoru`, `sagardotegi`, `tottori_ame`, `roros_vinter`, `uji_hatsu`, `bucovina`, `kurama_hi`, `gauja_song`, `tokushima_fly`, `podhale_zima`, `echizen_su`, `ripolles`, `awa_sukumo`, `emmental`, `dazaifu_ume`, `szekely`, `suo_noh`, `pagaruyung`, `negoro`, `stave`.

## Selected Showcase Plates

### Gothic Cathedral Lucerna Crossing Lantern

![Gothic Cathedral Lucerna Crossing Lantern](../docs/monuments/lucerna-crossing-lantern.jpg)

### Kemer Ottoman Aqueduct Bridge & Domed Customs Court

![Kemer Ottoman Aqueduct Bridge & Domed Customs Court](../docs/monuments/kemer-aqueduct-bridge.jpg)

### Andalusi Mirage Muqarnas Aqueduct Palace

![Andalusi Mirage Muqarnas Aqueduct Palace](../docs/monuments/mirage-andalusi-palace.jpg)

### Neuschwanstein Lohengrin Cliff Theatre

![Neuschwanstein Lohengrin Cliff Theatre](../docs/monuments/lohengrin-cliff-theatre.jpg)

### Beijing Qiniandian Triple-Eave Prayer Hall

![Beijing Qiniandian Triple-Eave Prayer Hall](../docs/monuments/qiniandian-prayer-hall.jpg)

### Bhutanese Punakha Eight-Tier Cantilever Bridge Fortress

![Bhutanese Punakha Eight-Tier Cantilever Bridge Fortress](../docs/monuments/punakha-bridge-fortress.jpg)

### Aki Tidal Noh Theatre with Suspended Acoustic Jars

![Aki Tidal Noh Theatre with Suspended Acoustic Jars](../docs/monuments/akinoh-tidal-theatre.jpg)

### Ryogoku Octagonal Sumo Amphitheatre

![Ryogoku Octagonal Sumo Amphitheatre](../docs/monuments/ryogoku-sumo-arena.jpg)

### Château de Chambord Double-Helix Keep

![Château de Chambord Double-Helix Keep](../docs/monuments/neon-chambord-helix.jpg)

### Florence Duomo Double-Shell Cupola

![Florence Duomo Double-Shell Cupola](../docs/monuments/neon-florence-duomo.jpg)

### Himeji Shirasagi-jō Linked Keep Complex

![Himeji Shirasagi-jō Linked Keep Complex](../docs/monuments/neon-himeji-shirasagi.jpg)

### Hagia Sophia Great Pendentive Basilica

![Hagia Sophia Great Pendentive Basilica](../docs/monuments/neon-hagia-sophia.jpg)

### Roman Pantheon Coffered Oculus Rotunda

![Roman Pantheon Coffered Oculus Rotunda](../docs/monuments/neon-roman-pantheon.jpg)

### Kizhi Pogost 22-Dome Transfiguration Cathedral

![Kizhi Pogost 22-Dome Transfiguration Cathedral](../docs/monuments/neon-kizhi-pogost.jpg)

