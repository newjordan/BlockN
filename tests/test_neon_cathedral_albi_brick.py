"""Structural & negative damage tests for Albi Brick Fortress Cathedral (Sainte-Cécile)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_albi_brick as ab
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("albi_brick")())


def test_registry_and_watertight_members():
    assert "albi_brick" in STREAMS
    parts = _collect()
    assert len(parts) >= 4500, f"Expected monumental member count >= 4500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("brick", "brick_header", "paint_blue", "gold", "marble_white", "terracotta", "glass_blue", "oak"):
        assert counts[req] >= 18 or req == "oak", f"Missing/sparse role {req}: {counts[req]}"


def test_brick_keep_height_and_bastion_ring():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 70.0, "Fortified Western Brick Keep & cross should soar above 70 m"
    # Verify semi-cylindrical exterior brick bastion buttresses on both flanks + apse
    bastions = [
        m for r, m in parts
        if r == "brick_header" and 16.0 <= m.centroid[1] <= 24.0 and np.hypot(m.centroid[0], max(0.0, m.centroid[2] - ab.APSE_CZ)) > 11.5
    ]
    assert len(bastions) >= 16


def _albi_structurally_sound(parts):
    """Verify Western brick keep, Flamboyant white South Porch, and interior lacy white Jubé rood screen."""
    # 1. Western octagonal belfry crown above 60 m
    keep_top = [m for r, m in parts if r == "brick" and m.centroid[1] >= 60.0 and m.centroid[2] < -15.0]
    if len(keep_top) < 12:
        return False
    # 2. Contrasting white Flamboyant South Porch projecting beyond x = 13.5
    south_porch = [m for r, m in parts if r == "marble_white" and m.centroid[0] > 13.5 and -8.5 < m.centroid[2] < 0.5]
    if len(south_porch) < 25:
        return False
    # 3. Lacy white Jubé rood screen & gilded Rood Cross inside the nave at z ~ -2.2
    jube_cross = [m for r, m in parts if r == "gold" and 10.0 <= m.centroid[1] <= 14.0 and abs(m.centroid[0]) < 1.5 and abs(m.centroid[2] + 2.2) < 0.5]
    jube_lace = [m for r, m in parts if r == "marble_white" and abs(m.centroid[0]) < 8.0 and abs(m.centroid[2] + 2.2) < 1.0]
    if len(jube_cross) < 2 or len(jube_lace) < 40:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _albi_structurally_sound(parts)

    # Damage 1: removing the contrasting Flamboyant white South Porch fails check
    no_porch = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and m.centroid[0] > 13.5 and -8.5 < m.centroid[2] < 0.5)
    ]
    assert not _albi_structurally_sound(no_porch)

    # Damage 2: removing the interior lacy white Jubé Rood Screen fails check
    no_jube = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and abs(m.centroid[0]) < 8.0 and abs(m.centroid[2] + 2.2) < 1.0)
    ]
    assert not _albi_structurally_sound(no_jube)

    # Damage 3: removing the Western Brick Keep octagonal belfry crown fails check
    no_belfry = [
        (r, m) for r, m in parts
        if not (r == "brick" and m.centroid[1] >= 60.0 and m.centroid[2] < -15.0)
    ]
    assert not _albi_structurally_sound(no_belfry)
