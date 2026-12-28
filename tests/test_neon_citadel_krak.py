"""Structural verification and negative damage tests for Krak des Chevaliers."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_krak as krak
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('krak')())


def _aqueduct_channel_intact(items) -> bool:
    """Verify continuous vaulted aqueduct arches & elevated water channel across the southern Birket moat."""
    water_boxes = [
        (m.vertices.min(0), m.vertices.max(0))
        for role, m in items
        if role == 'water' and m.vertices[:, 1].min() > 5.5
    ]
    if len(water_boxes) < krak.AQUEDUCT_N_ARCHES:
        return False
    # Check continuous Z span from southern curtain to inner talus at aqueduct X
    z_min = min(lo[2] for lo, _ in water_boxes)
    z_max = max(hi[2] for _, hi in water_boxes)
    if z_min > krak.AQUEDUCT_Z_SOUTH + 0.25 or z_max < krak.AQUEDUCT_Z_NORTH - 0.25:
        return False
    # Check each segment stays aligned at AQUEDUCT_X and level at deck_y = 6.2
    for lo, hi in water_boxes:
        cx = 0.5 * (lo[0] + hi[0])
        if abs(cx - krak.AQUEDUCT_X) > 0.35:
            return False
        if not (6.0 <= lo[1] <= 6.35):
            return False
    return True


def _loggia_oculi_intact(items) -> bool:
    """Verify all 7 Gothic loggia bays have pierced circular oculus tracery rings centered on the loggia plane."""
    loggia_x = krak.HALL_X1 + 1.85
    bay_z = (krak.HALL_Z1 - krak.HALL_Z0) / krak.LOGGIA_BAYS
    oculus_stones = [
        m.vertices.mean(0)
        for role, m in items
        if role == 'keystone'
        and abs(m.vertices.mean(0)[0] - loggia_x) < 0.35
        and 9.8 <= m.vertices.mean(0)[1] <= 11.2
    ]
    if len(oculus_stones) < krak.LOGGIA_BAYS * 12:
        return False
    for b in range(krak.LOGGIA_BAYS):
        zc = krak.HALL_Z0 + (b + 0.5) * bay_z
        ring = [p for p in oculus_stones if abs(p[2] - zc) < 0.65]
        if len(ring) != 12:
            return False
        radii = [np.hypot(p[1] - 10.48, p[2] - zc) for p in ring]
        if not all(0.28 <= r <= 0.44 for r in radii):
            return False
    return True


def test_krak_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('bedrock', 'talus', 'ashlar', 'corbel', 'coping', 'moat', 'water', 'voussoir', 'keystone', 'vault', 'rib', 'stair'):
        assert counts[required] > 0, f'missing architectural role {required}'

    # Verify every single member is strictly watertight with finite positive volume
    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_krak_concentric_elevation_and_subterranean_vaults():
    items = _collect_members()
    # Southern keeps tower well above the outer curtain
    max_y = max(m.vertices[:, 1].max() for _, m in items)
    assert max_y > 28.0, f'central keep crown too low: {max_y}'
    # Subterranean vaults occupy y in [2.6, 5.8] beneath the y=6.0 courtyard
    sub_vaults = [m for role, m in items if role == 'vault' and m.vertices[:, 1].max() < 5.95]
    assert len(sub_vaults) >= 120, f'expected rich subterranean vaulted chambers, got {len(sub_vaults)}'
    assert _aqueduct_channel_intact(items)
    assert _loggia_oculi_intact(items)


@pytest.mark.parametrize('shift', [np.array([0.8, 0.0, 0.0]), np.array([0.0, 0.6, 0.0])])
def test_krak_negative_displaced_aqueduct_detected(shift):
    items = _collect_members()
    assert _aqueduct_channel_intact(items)
    # Displace one elevated aqueduct water-channel segment
    damaged = []
    did_damage = False
    for role, mesh in items:
        m = mesh.copy()
        if not did_damage and role == 'water' and m.vertices[:, 1].min() > 5.5:
            m.apply_translation(shift)
            did_damage = True
        damaged.append((role, m))
    assert did_damage
    assert not _aqueduct_channel_intact(damaged)


def test_krak_negative_missing_loggia_oculus_stone_detected():
    items = _collect_members()
    assert _loggia_oculi_intact(items)
    loggia_x = krak.HALL_X1 + 1.85
    # Remove one Gothic oculus ring stone
    damaged = []
    removed = False
    for role, mesh in items:
        c = mesh.vertices.mean(0)
        if not removed and role == 'keystone' and abs(c[0] - loggia_x) < 0.35 and 9.8 <= c[1] <= 11.2:
            removed = True
            continue
        damaged.append((role, mesh))
    assert removed
    assert not _loggia_oculi_intact(damaged)
