"""Structural & negative damage tests for Santa Maria della Salute (Venice)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_venice_salute as vs
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("venice_salute")())


def test_registry_and_watertight_members():
    assert "venice_salute" in STREAMS
    parts = _collect()
    assert len(parts) >= 2000, f"Expected monumental member count >= 2000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_white", "travertine", "lead", "gold", "glass_gold"):
        assert counts[req] >= 10, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["water"] >= 1


def test_double_dome_and_16_spiral_orecchioni():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 55.0, "Great Dome lantern & Virgin statue should rise above 55 m"
    # Verify all 16 giant spiral volute orecchioni statues encircling radius ~16 m at y in 20..25!
    statues = [
        m for r, m in parts
        if r == "marble_white" and 21.5 <= m.centroid[1] <= 23.0 and 15.0 <= np.hypot(m.centroid[0], m.centroid[2]) <= 18.0
    ]
    assert len(statues) >= 16


def _salute_structurally_sound(parts):
    """Verify 16 spiral volutes, Great Dome + Secondary Choir Dome, and Twin Venetian Campanili."""
    # 1. All 16 giant spiral volute prophet statues encircling the Great Dome drum
    statues = [
        m for r, m in parts
        if r == "marble_white" and 21.5 <= m.centroid[1] <= 23.0 and 15.0 <= np.hypot(m.centroid[0], m.centroid[2]) <= 18.0
    ]
    if len(statues) < 16:
        return False
    # 2. Secondary Choir Dome & finial at z ~ CHOIR_Z (24.8)
    choir_top = [m for r, m in parts if r == "gold" and m.centroid[1] >= 39.0 and abs(m.centroid[2] - vs.CHOIR_Z) < 1.5]
    if len(choir_top) < 1:
        return False
    # 3. Twin rear Venetian Campanili bells on BOTH +X and -X at z > 30
    bell_e = [m for r, m in parts if r == "bronze" and m.centroid[2] > 30.0 and m.centroid[0] > 8.0]
    bell_w = [m for r, m in parts if r == "bronze" and m.centroid[2] > 30.0 and m.centroid[0] < -8.0]
    if len(bell_e) < 1 or len(bell_w) < 1:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _salute_structurally_sound(parts)

    # Damage 1: removing one quadrant of the 16 spiral volutes & statues fails check
    no_volutes = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and 21.5 <= m.centroid[1] <= 23.0 and m.centroid[0] > 10.0)
    ]
    assert not _salute_structurally_sound(no_volutes)

    # Damage 2: removing the Secondary Choir Sanctuary Dome fails twin-dome check
    no_choir_dome = [
        (r, m) for r, m in parts
        if not (r == "gold" and m.centroid[1] >= 39.0 and abs(m.centroid[2] - vs.CHOIR_Z) < 1.5)
    ]
    assert not _salute_structurally_sound(no_choir_dome)

    # Damage 3: removing one of the twin Baroque Campanili fails symmetry check
    no_west_camp = [(r, m) for r, m in parts if not (r == "bronze" and m.centroid[2] > 30.0 and m.centroid[0] < -8.0)]
    assert not _salute_structurally_sound(no_west_camp)
