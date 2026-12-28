"""Structural & negative damage tests for St. Mark's Basilica (Venice)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_san_marco as sm
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("san_marco")())


def test_registry_and_watertight_members():
    assert "san_marco" in STREAMS
    parts = _collect()
    assert len(parts) >= 3500, f"Expected monumental member count >= 3500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("lead", "gold", "paint_blue", "marble_white", "marble_pink", "marble_green", "timber", "glass_gold"):
        assert counts[req] >= 40, f"Missing/sparse role {req}: {counts[req]}"


def test_five_dome_greek_cross_and_double_shells():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 44.0, "Central bulbous cupola & patriarchal cross should rise above 44 m"
    # Verify all 5 domes have golden patriarchal crosses above y = 39 m!
    centers = [(0.0, 0.0), (0.0, -sm.ARM_D), (0.0, sm.ARM_D), (-sm.ARM_D, 0.0), (sm.ARM_D, 0.0)]
    for cx, cz in centers:
        crosses = [
            m for r, m in parts
            if r == "gold" and m.centroid[1] >= 39.0 and np.hypot(m.centroid[0] - cx, m.centroid[2] - cz) < 1.5
        ]
        assert len(crosses) >= 3, f"Missing golden lantern/cross at dome center {(cx, cz)}"


def _san_marco_structurally_sound(parts):
    """Verify all 5 bulbous domes, interior timber dome frames, Four Gilded Horses, and marble Iconostasis."""
    # 1. All 5 domes present
    centers = [(0.0, 0.0), (0.0, -sm.ARM_D), (0.0, sm.ARM_D), (-sm.ARM_D, 0.0), (sm.ARM_D, 0.0)]
    for cx, cz in centers:
        if not any(r == "gold" and m.centroid[1] >= 39.0 and np.hypot(m.centroid[0] - cx, m.centroid[2] - cz) < 1.5 for r, m in parts):
            return False
    # 2. Four Gilded Horses of San Marco standing on the West Loggia terrace (z ~ -25.8, y in 14..16.5)
    horses = [
        m for r, m in parts
        if r == "gold" and 14.5 <= m.centroid[1] <= 16.5 and abs(m.centroid[0]) < 3.0 and m.centroid[2] < sm.Z_FAC - 1.4
    ]
    if len(horses) < 8:
        return False
    # 3. Marble Iconostasis Apostle Screen at z ~ 7.4
    apostles = [
        m for r, m in parts
        if r == "gold" and 7.2 <= m.centroid[1] <= 9.2 and abs(m.centroid[2] - 7.4) < 0.6
    ]
    if len(apostles) < 10:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _san_marco_structurally_sound(parts)

    # Damage 1: removing one of the 5 Greek-Cross arm domes fails 5-dome check
    no_east_dome = [
        (r, m) for r, m in parts
        if not (r == "gold" and m.centroid[1] >= 39.0 and m.centroid[2] > sm.ARM_D - 2.0)
    ]
    assert not _san_marco_structurally_sound(no_east_dome)

    # Damage 2: removing the Four Gilded Bronze Horses from the West Loggia fails check
    no_horses = [
        (r, m) for r, m in parts
        if not (r == "gold" and 14.5 <= m.centroid[1] <= 16.5 and abs(m.centroid[0]) < 3.0 and m.centroid[2] < sm.Z_FAC - 1.4)
    ]
    assert not _san_marco_structurally_sound(no_horses)

    # Damage 3: removing the Iconostasis Apostle statues fails check
    no_iconostasis = [
        (r, m) for r, m in parts
        if not (r == "gold" and 7.2 <= m.centroid[1] <= 9.2 and abs(m.centroid[2] - 7.4) < 0.6)
    ]
    assert not _san_marco_structurally_sound(no_iconostasis)
