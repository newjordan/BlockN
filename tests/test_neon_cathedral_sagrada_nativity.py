"""Structural & negative damage tests for Basílica de la Sagrada Família (Gaudí)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_sagrada_nativity as sf
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("sagrada_nativity")())


def test_registry_and_watertight_members():
    assert "sagrada_nativity" in STREAMS
    parts = _collect()
    assert len(parts) >= 3500, f"Expected monumental member count >= 3500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "limestone", "marble_white", "marble_pink", "gold", "glass_blue", "glass_red", "glass_emerald", "glass_gold"):
        assert counts[req] >= 20, f"Missing/sparse role {req}: {counts[req]}"


def test_tower_of_jesus_christ_and_four_nativity_towers():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 107.0, "Tower of Jesus Christ & 3D cross should soar above 107 m"
    # Verify all 4 Parabolic Nativity Bell Towers exist along Z_NAT (-16) above y = 70 m!
    nat_xs = sorted({
        round(m.centroid[0], 0)
        for r, m in parts
        if m.centroid[1] >= 70.0 and abs(m.centroid[2] - sf.Z_NAT) < 2.5 and abs(m.centroid[0]) > 2.0
    })
    assert any(x < -11 for x in nat_xs) and any(-8 < x < -3 for x in nat_xs)
    assert any(3 < x < 8 for x in nat_xs) and any(x > 11 for x in nat_xs)


def _sagrada_structurally_sound(parts):
    """Verify 4 Nativity Towers, central 3D Cross of Jesus Christ, and branching interior tree-column limbs."""
    # 1. Central 3D 4-armed golden cross above y = 100 m
    jesus_cross = [m for r, m in parts if r == "gold" and m.centroid[1] >= 100.0 and np.hypot(m.centroid[0], m.centroid[2] - 11.0) < 4.5]
    if len(jesus_cross) < 3:
        return False
    # 2. All 4 Nativity towers above 70 m
    nat_t = [m.centroid[0] for r, m in parts if m.centroid[1] >= 70.0 and abs(m.centroid[2] - sf.Z_NAT) < 2.5]
    if not (any(x < -11 for x in nat_t) and any(-8 < x < -3 for x in nat_t) and any(3 < x < 8 for x in nat_t) and any(x > 11 for x in nat_t)):
        return False
    # 3. Inclined branching tree-column limbs (limestone struts at y in 20..30 inside nave)
    limbs = [m for r, m in parts if r == "limestone" and 20.0 <= m.centroid[1] <= 29.5 and -10.0 < m.centroid[2] < 17.0]
    if len(limbs) < 40:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _sagrada_structurally_sound(parts)

    # Damage 1: knocking off the 3D Golden Cross of Jesus Christ fails check
    no_cross = [(r, m) for r, m in parts if not (r == "gold" and m.centroid[1] >= 100.0)]
    assert not _sagrada_structurally_sound(no_cross)

    # Damage 2: removing one of the 4 Nativity Bell Towers fails 4-tower check
    no_outer_tower = [
        (r, m) for r, m in parts
        if not (m.centroid[1] >= 70.0 and abs(m.centroid[2] - sf.Z_NAT) < 2.5 and m.centroid[0] > 11.0)
    ]
    assert not _sagrada_structurally_sound(no_outer_tower)

    # Damage 3: removing Gaudí's inclined branching tree-column limbs fails forest support check
    no_limbs = [
        (r, m) for r, m in parts
        if not (r == "limestone" and 20.0 <= m.centroid[1] <= 29.5 and -10.0 < m.centroid[2] < 17.0)
    ]
    assert not _sagrada_structurally_sound(no_limbs)
