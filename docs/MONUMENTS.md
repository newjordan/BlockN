# Monumental Stone & Timber Collection

Continuous dual-track architectural expansion of BlockN combining monumental stone masonry (castles, citadels, Gothic cathedrals, Byzantine/Ottoman/Andalusi vaulted complexes, and fortified aqueducts) with monumental timber & Japanese/world carpentry (multi-storey keeps, `garan` temple precincts, `kigumi` joinery assemblies, and global wood cathedrals, palaces, bridges, and theatres).

- **Architecture modules in `core/architecture/`:** `979`
- **Indexed timber monument streams (`core.architecture.timber_monuments.STREAMS`):** `436`
- **Synced source revisions:** stone `d2b4c25` · timber `102c9f4`
- **Namespace resolution:** Timber modules colliding with stone slugs are published cleanly under prefixed names (`funduq` -> `timber_funduq`, `tersane` -> `timber_tersane`).


## Quickstart

```python
from core.architecture.timber_monuments import STREAMS, builder

print(f"{len(STREAMS)} timber monuments available")
members = builder("qiniandian")()  # (role, trimesh.Trimesh) pairs
```

```sh
# Build any registered historic stone or timber architect via the BlockN CLI
python -m blockn make norman-shell-keep --seed 13 --bundle builds/shell-keep
python -m blockn make chinese-palace-hall --seed 5 --bundle builds/palace
python -m blockn make stave-church --seed 7 --bundle builds/stave
```

Recent timber monument streams: `savonlinna`, `shinchi`, `roros_sieve`, `gion`, `paro_range`, `otaru_yuki`, `gondar_council`, `akita_bowl`, `bergen`, `aizu_spiral`, `maramures_bells`, `wakasa`, `mestia`, `takayama_yatai`, `zulawy`, `gujo_odori`, `dalarna`, `tsugaru_ito`, `pinisi`, `kaga_haku`, `waka_hourua`, `sakai_ko`, `krumlov`, `stave`.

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

