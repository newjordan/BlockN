"""Structural & negative damage tests for Basilica of San Vitale, Ravenna."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_san_vitale_ravenna as sv
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("san_vitale_ravenna")())


def test_registry_and_watertight_members():
    assert "san_vitale_ravenna" in STREAMS
    parts = _collect()
    assert len(parts) >= 1100, f"Expected monumental member count >= 1100, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("terracotta", "brick_header", "marble_white", "marble_green", "marble_pink", "gold", "glass_emerald", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_double_octagon_and_dome_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 34.0, "Octagonal terracotta dome roof & cross should soar above 34 m"
    # Verify golden-emerald lightweight octagonal dome above y = 23.2 m
    dome = [m for r, m in parts if r in ("gold", "glass_emerald") and 23.2 <= m.centroid[1] <= 30.0]
    assert len(dome) >= 30, f"Expected lightweight octagonal mosaic dome segments, got {len(dome)}"


def _san_vitale_structurally_sound(parts):
    """Verify 7 billowing two-storey columnar exedrae, Justinian emerald/gold Presbytery, and skewed West Narthex."""
    # 1. Two-storey Proconnesian marble columns bulging inside the 7 semicircular exedrae (`r in 8.8..11.2, y in 1..15`)
    exedra_cols = [
        m for r, m in parts
        if r in ("marble_green", "marble_pink")
        and 1.0 <= m.centroid[1] <= 15.0
        and 8.5 <= np.hypot(m.centroid[0], m.centroid[2]) <= 11.4
    ]
    if len(exedra_cols) < 24:
        return False
    # 2. Luminous Gold & Emerald Justinian Imperial Presbytery projecting east (`z > 10.0`)
    presb = [
        m for r, m in parts
        if r in ("gold", "glass_emerald") and m.centroid[2] >= 10.0 and abs(m.centroid[0]) <= 5.5
    ]
    if len(presb) < 12:
        return False
    # 3. Skewed Bi-Apsidal West Narthex (`Ardica`) projecting west (`z < -15.5`)
    ardica = [m for r, m in parts if m.centroid[2] < -15.5]
    if len(ardica) < 8:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _san_vitale_structurally_sound(parts)

    # Damage 1: stripping the Proconnesian marble columns from the 7 billowing exedrae fails check
    no_exedrae = [
        (r, m) for r, m in parts
        if not (r in ("marble_green", "marble_pink") and 1.0 <= m.centroid[1] <= 15.0 and 8.5 <= np.hypot(m.centroid[0], m.centroid[2]) <= 11.4)
    ]
    assert not _san_vitale_structurally_sound(no_exedrae)

    # Damage 2: removing the Justinian/Theodora golden-emerald Presbytery fails check
    no_presb = [
        (r, m) for r, m in parts
        if not (r in ("gold", "glass_emerald") and m.centroid[2] >= 10.0)
    ]
    assert not _san_vitale_structurally_sound(no_presb)

    # Damage 3: removing the skewed bi-apsidal West Narthex fails check
    no_ardica = [(r, m) for r, m in parts if m.centroid[2] >= -15.5]
    assert not _san_vitale_structurally_sound(no_ardica)
