"""Structural verification and negative damage tests for Château de Chambord."""
from __future__ import annotations

from collections import Counter
from math import atan2, pi, tau
import numpy as np
import pytest

from core.architecture import neon_citadel_chambord as chambord
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('chambord')())


def _double_helix_interlock_intact(items) -> bool:
    """Verify two 180°-opposed helical stair flights with >= 2.8m headroom and clear central light well."""
    flight_a = []
    flight_b = []
    for role, m in items:
        c = m.vertices.mean(0)
        r = np.hypot(c[0], c[2])
        if not (chambord.HELIX_R_WELL_OUT <= r <= chambord.HELIX_R_TREAD_OUT and -0.2 <= c[1] <= chambord.HELIX_Y1 + 0.1):
            continue
        if role == 'stair':
            flight_a.append((c[1], atan2(c[2], c[0]) % tau, m.vertices.min(0), m.vertices.max(0)))
        elif role == 'quoin':
            flight_b.append((c[1], atan2(c[2], c[0]) % tau, m.vertices.min(0), m.vertices.max(0)))
    if len(flight_a) != chambord.HELIX_STEPS_PER_FLIGHT or len(flight_b) != chambord.HELIX_STEPS_PER_FLIGHT:
        return False

    # Sort both flights by elevation and verify exact 180° (pi rad) opposition at matching heights
    flight_a.sort(key=lambda t: t[0])
    flight_b.sort(key=lambda t: t[0])
    for (ya, aa, _, _), (yb, ab, _, _) in zip(flight_a, flight_b):
        if abs(ya - yb) > 0.12:
            return False
        d_ang = abs(((ab - aa + pi) % tau) - pi)
        if abs(d_ang - pi) > 0.18:
            return False

    # Verify vertical headroom between Flight A and Flight B at the same azimuth is >= 2.8m (half-turn pitch = 3.2m)
    for ya, aa, _, _ in flight_a[::4]:
        same_az = [abs(ya - yb) for yb, ab, _, _ in flight_b if abs(((ab - aa + pi) % tau) - pi) < 0.08]
        if same_az and min(same_az) < 2.75:
            return False

    # Verify central light well (r < HELIX_R_WELL_IN - 0.1) is completely clear of stair treads & floors from y=0..25
    for role, m in items:
        if role in ('stair', 'quoin', 'flagstone'):
            lo, hi = m.vertices.min(0), m.vertices.max(0)
            if hi[1] > 0.1 and lo[1] < 24.0:
                if lo[0] < 0.5 and hi[0] > -0.5 and lo[2] < 0.5 and hi[2] > -0.5:
                    return False
    return True


def test_chambord_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('limestone', 'trim', 'blueslate', 'darkstone', 'stair', 'quoin', 'vault', 'rib', 'copper', 'gold', 'moat'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_chambord_double_helix_and_lantern_height():
    items = _collect_members()
    max_y = max(m.vertices[:, 1].max() for _, m in items)
    assert max_y > 39.0, f'central Tour-Lanterne finial too low: {max_y}'
    assert _double_helix_interlock_intact(items)


@pytest.mark.parametrize('shift', [np.array([0.0, 0.85, 0.0]), np.array([1.2, 0.0, 0.0])])
def test_chambord_negative_displaced_helix_tread_detected(shift):
    items = _collect_members()
    assert _double_helix_interlock_intact(items)
    damaged = []
    did_damage = False
    for role, mesh in items:
        m = mesh.copy()
        if not did_damage and role == 'stair' and 4.0 < m.vertices[:, 1].mean() < 8.0:
            m.apply_translation(shift)
            did_damage = True
        damaged.append((role, m))
    assert did_damage
    assert not _double_helix_interlock_intact(damaged)


def test_chambord_negative_blocked_light_well_detected():
    from core.architecture.neon_citadel_masonry import box
    items = _collect_members()
    assert _double_helix_interlock_intact(items)
    # Plug the central light well with an illegal floor slab
    items.append(('flagstone', box(-0.9, 0.9, 9.0, 9.4, -0.9, 0.9)))
    assert not _double_helix_interlock_intact(items)
