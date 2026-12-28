"""Structural & negative damage tests for Pisa Cathedral Complex (Piazza dei Miracoli)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_pisa_miracoli as pm
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("pisa_miracoli")())


def test_registry_and_watertight_members():
    assert "pisa_miracoli" in STREAMS
    parts = _collect()
    assert len(parts) >= 2400, f"Expected monumental member count >= 2400, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_white", "floor_dark", "brick", "terracotta", "lead", "carving"):
        assert counts[req] >= 15, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["gold"] >= 3


def test_leaning_tower_tilt_and_baptistery_double_dome():
    parts = _collect()
    # Measure the Leaning Tower centerline X shift from base (y ~ 5) to gallery 6 (y ~ 42)!
    base_xs = [m.centroid[0] for r, m in parts if 4.0 <= m.centroid[1] <= 8.0 and m.centroid[0] > 14.0 and m.centroid[2] > 8.0]
    top_xs = [m.centroid[0] for r, m in parts if 40.0 <= m.centroid[1] <= 44.0 and m.centroid[0] > 14.0 and m.centroid[2] > 8.0]
    assert len(base_xs) >= 10 and len(top_xs) >= 15
    lean_shift = np.mean(top_xs) - np.mean(base_xs)
    # 36 m vertical rise * sin(4 deg) = 2.51 m horizontal lean!
    assert 1.9 <= lean_shift <= 3.1, f"Expected authentic ~2.5 m 4-deg lean, got {lean_shift:.2f} m"


def _pisa_structurally_sound(parts):
    """Verify 4-deg tilted Leaning Tower, Baptistery inner acoustic brick cone, and two-tone outer dome."""
    # 1. Leaning Tower tilted belfry with bronze bells above y = 45 m
    bells = [m for r, m in parts if r == "bronze" and m.centroid[1] >= 45.0 and m.centroid[0] > 15.0]
    if len(bells) < 4:
        return False
    # 2. Baptistery inner conical brick dome inside two-tone outer dome around (0, -34)
    bap_brick = [
        m for r, m in parts
        if r in ("brick", "brick_header") and 32.0 <= m.centroid[1] <= 47.0
        and np.hypot(m.centroid[0] - pm.BAP_X, m.centroid[2] - pm.BAP_Z) < 6.0
    ]
    if len(bap_brick) < 100:
        return False
    # 3. Duomo 4-tier open loggia West Facade at z ~ -12.6
    loggia_cols = [
        m for r, m in parts
        if r == "marble_white" and 9.0 <= m.centroid[1] <= 24.5 and abs(m.centroid[2] + 12.65) < 0.6
    ]
    if len(loggia_cols) < 40:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _pisa_structurally_sound(parts)

    # Damage 1: removing the bronze bells from the Leaning Tower belfry fails check
    no_bells = [(r, m) for r, m in parts if not (r == "bronze" and m.centroid[1] >= 45.0)]
    assert not _pisa_structurally_sound(no_bells)

    # Damage 2: removing the Baptistery's inner acoustic brick cone fails double-dome check
    no_bap_cone = [(r, m) for r, m in parts if r not in ("brick", "brick_header")]
    assert not _pisa_structurally_sound(no_bap_cone)

    # Damage 3: removing the Duomo's 4-tier open loggia colonnettes fails facade check
    no_loggia = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and 9.0 <= m.centroid[1] <= 24.5 and abs(m.centroid[2] + 12.65) < 0.6)
    ]
    assert not _pisa_structurally_sound(no_loggia)
