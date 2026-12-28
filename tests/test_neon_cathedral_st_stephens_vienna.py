"""Structural & negative damage tests for St. Stephen's Cathedral, Vienna (Stephansdom)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_st_stephens_vienna as sv
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("st_stephens_vienna")())


def test_registry_and_watertight_members():
    assert "st_stephens_vienna" in STREAMS
    parts = _collect()
    assert len(parts) >= 4500, f"Expected monumental member count >= 4500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("limestone", "carving", "vault", "copper", "terracotta", "glass_gold", "slate", "timber", "gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_steffl_136m_spire_and_asymmetrical_north_dome():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 136.0, "South Tower ('Steffl') Imperial Double Cross should soar to ~136.4 m"
    # Verify Vienna's iconic asymmetry: South Tower (x > 10) rises to 136 m while unfinished North Tower (x < -10) stops at ~70 m!
    south_max = max(m.vertices[:, 1].max() for _, m in parts if m.centroid[0] > 10.0)
    north_max = max(m.vertices[:, 1].max() for _, m in parts if m.centroid[0] < -10.0)
    assert south_max >= 136.0 and north_max <= 74.0, f"Expected asymmetrical towers (south={south_max:.1f}, north={north_max:.1f})"


def _vienna_structurally_sound(parts):
    """Verify polychrome chevron glazed-tile roof, 136 m Steffl spire crockets, and copper-domed North Tower."""
    # 1. Polychrome glazed-tile chevron roof slopes (`y = 28.5..60`, `|x| <= 13`) combining copper, gold, terracotta & slate
    roof_roles = Counter(
        r for r, m in parts
        if 29.0 <= m.centroid[1] <= 59.5 and abs(m.centroid[0]) <= 13.0 and -18.0 <= m.centroid[2] <= 12.0
    )
    if min(roof_roles["copper"], roof_roles["glass_gold"], roof_roles["terracotta"], roof_roles["slate"]) < 40:
        return False
    # 2. Steffl octagonal openwork spire & crockets above y = 96 m
    steffl_top = [m for r, m in parts if m.centroid[1] >= 96.0 and m.centroid[0] > 10.0]
    if len(steffl_top) < 60:
        return False
    # 3. 1578 green-copper Renaissance onion cupola crowning unfinished North Tower (`x < -11, y = 59..68`)
    north_dome = [m for r, m in parts if r == "copper" and m.centroid[0] < -11.0 and 59.0 <= m.centroid[1] <= 68.0]
    if len(north_dome) < 2:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _vienna_structurally_sound(parts)

    # Damage 1: stripping emerald-green glazed chevron tiles off the giant roof fails polychrome mosaic check
    no_green_tiles = [
        (r, m) for r, m in parts
        if not (r == "copper" and 29.0 <= m.centroid[1] <= 59.5 and abs(m.centroid[0]) <= 13.0)
    ]
    assert not _vienna_structurally_sound(no_green_tiles)

    # Damage 2: decapitating the 136 m Steffl South Spire above y = 96 m fails spire check
    no_steffl = [(r, m) for r, m in parts if not (m.centroid[1] >= 96.0 and m.centroid[0] > 10.0)]
    assert not _vienna_structurally_sound(no_steffl)

    # Damage 3: removing the 1578 Renaissance copper onion dome off the North Tower fails check
    no_north_dome = [
        (r, m) for r, m in parts
        if not (r == "copper" and m.centroid[0] < -11.0 and 59.0 <= m.centroid[1] <= 68.0)
    ]
    assert not _vienna_structurally_sound(no_north_dome)
