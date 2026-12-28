"""Structural & negative damage tests for Henry VII Lady Chapel (Westminster Abbey)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_westminster_henry7 as h7
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("westminster_henry7")())


def test_registry_and_watertight_members():
    assert "westminster_henry7" in STREAMS
    parts = _collect()
    assert len(parts) >= 7500, f"Expected monumental member count >= 7500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("vault", "rib", "carving", "glass_blue", "glass_red", "oak", "gold", "bronze", "tracery"):
        assert counts[req] >= 20, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["buttress"] >= 16


def test_hovering_pendant_cones_and_turret_cupolas():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 28.0, "Tudor ogee cupola turrets should rise above 28 m"
    # Verify all 8 hovering stalactite pendant cones suspended inboard at x = ±PEND_X (2.85 m) and y ~ 14.6!
    pendants = [
        m.centroid for r, m in parts
        if r == "gold" and 14.2 <= m.centroid[1] <= 15.1 and 2.5 <= abs(m.centroid[0]) <= 3.2
    ]
    assert len(pendants) == 8, f"Expected 8 hovering stalactite pendant tips (4 interior bay lines x 2 sides), got {len(pendants)}"


def _henry7_structurally_sound(parts):
    """Verify all 8 hovering pendant fan cones, Knights' heraldic banners, and Henry VII's bronze tomb grille."""
    # 1. All 8 hovering stalactite pendant tips
    pendants = [
        m.centroid for r, m in parts
        if r == "gold" and 14.2 <= m.centroid[1] <= 15.1 and 2.5 <= abs(m.centroid[0]) <= 3.2
    ]
    if len(pendants) != 8:
        return False
    # 2. Hanging heraldic Knights of the Bath banners above oak stalls (y in 7.5..9.5)
    banners = [
        m for r, m in parts
        if r in ("paint_red", "paint_blue") and 7.5 <= m.centroid[1] <= 9.8 and 1.5 <= abs(m.centroid[0]) <= 4.0
    ]
    if len(banners) < 6:
        return False
    # 3. Torrigiano's gilded bronze tomb grille in East Apse (z > 11.5)
    tomb_bronze = [m for r, m in parts if r == "bronze" and m.centroid[2] > 11.5]
    if len(tomb_bronze) < 18:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _henry7_structurally_sound(parts)

    # Damage 1: removing one hovering stalactite pendant cone breaks symmetry
    no_one_pendant = [
        (r, m) for r, m in parts
        if not (r == "gold" and 14.2 <= m.centroid[1] <= 15.1 and m.centroid[0] > 2.5 and abs(m.centroid[2] - 3.0) < 0.5)
    ]
    assert not _henry7_structurally_sound(no_one_pendant)

    # Damage 2: removing the Knights of the Bath heraldic banners fails check
    no_banners = [(r, m) for r, m in parts if r not in ("paint_red", "paint_blue")]
    assert not _henry7_structurally_sound(no_banners)

    # Damage 3: removing Henry VII's bronze tomb grille fails check
    no_tomb = [(r, m) for r, m in parts if not (r == "bronze" and m.centroid[2] > 11.5)]
    assert not _henry7_structurally_sound(no_tomb)
