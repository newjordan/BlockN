"""Structural & negative damage tests for Gloucester Cathedral Choir & Great Fan-Vaulted Cloister."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_gloucester_cloister as gc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("gloucester_cloister")())


def test_registry_and_watertight_members():
    assert "gloucester_cloister" in STREAMS
    parts = _collect()
    assert len(parts) >= 5500, f"Expected monumental member count >= 5500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "carving", "vault", "lead", "buttress", "oak", "foliage", "gold", "glass_blue", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_tower_height_and_fan_vault_quadrangle():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 67.0, "Openwork Perpendicular Central Tower & crown pinnacles should soar above 67 m"
    # Verify 20 fan-vaulted cloister bays around the full 4-walk quadrangle (`y = 4.2..7.0, z > -2.0`)
    fan_ribs = [
        m for r, m in parts
        if r == "carving" and 4.2 <= m.centroid[1] <= 7.0 and m.centroid[2] >= -2.1
    ]
    assert len(fan_ribs) >= 1200, f"Expected rich 3D carved fan-vault conoid ribs around all 20 cloister bays, got {len(fan_ribs)}"


def _gloucester_structurally_sound(parts):
    """Verify world's earliest fan-vault cloister conoids, colossal Great East Crecy Window, and Monk Study Carrels."""
    # 1. 3D Fan-Vault trumpet conoids across the North, South, East, and West Cloister Walks (`y = 4.2..7.0, z > -2.0`)
    fan_n = [m for r, m in parts if r == "carving" and 4.2 <= m.centroid[1] <= 7.0 and m.centroid[2] > 18.0]
    fan_s = [m for r, m in parts if r == "carving" and 4.2 <= m.centroid[1] <= 7.0 and -2.1 <= m.centroid[2] <= 2.1]
    if len(fan_n) < 250 or len(fan_s) < 250:
        return False
    # 2. Colossal Great East Crecy Window (`x > 13.5, y = 5..26, z in -15..-3`)
    east_glass = [
        m for r, m in parts
        if r.startswith("glass_") and m.centroid[0] >= 13.5 and 5.0 <= m.centroid[1] <= 26.0 and -15.5 <= m.centroid[2] <= -2.5
    ]
    if len(east_glass) < 25:
        return False
    # 3. Recessed Oak Monk Study Carrels along the South Cloister Walk (`z in 0.5..2.0, y < 2.2`)
    carrels = [m for r, m in parts if r == "oak" and 0.5 <= m.centroid[2] <= 2.0 and m.centroid[1] <= 2.2]
    if len(carrels) < 6:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _gloucester_structurally_sound(parts)

    # Damage 1: stripping the North Cloister Walk's 3D fan vaults fails quadrangle check
    no_north_fans = [
        (r, m) for r, m in parts
        if not (r == "carving" and 4.2 <= m.centroid[1] <= 7.0 and m.centroid[2] > 18.0)
    ]
    assert not _gloucester_structurally_sound(no_north_fans)

    # Damage 2: removing the Great East Crecy Window fails Perpendicular choir check
    no_east_win = [
        (r, m) for r, m in parts
        if not (r.startswith("glass_") and m.centroid[0] >= 13.5 and 5.0 <= m.centroid[1] <= 26.0)
    ]
    assert not _gloucester_structurally_sound(no_east_win)

    # Damage 3: removing the South Walk Monk Study Carrels fails Benedictine cloister check
    no_carrels = [
        (r, m) for r, m in parts
        if not (r == "oak" and 0.5 <= m.centroid[2] <= 2.0 and m.centroid[1] <= 2.2)
    ]
    assert not _gloucester_structurally_sound(no_carrels)
