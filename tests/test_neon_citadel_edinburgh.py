"""Structural verification and negative damage tests for Edinburgh Castle."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_edinburgh as edin
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('edinburgh')())


def _half_moon_cannons_hammerbeams_and_chapel_intact(items) -> bool:
    """Verify 7 Half-Moon Battery cannons, 6 Great Hall oak hammerbeam trusses & St. Margaret's Chapel."""
    # Check all 7 iron cannons mounted atop the Half-Moon Battery (y > 15.0, x > 10.0)
    cannons = [
        m for role, m in items
        if role == 'iron'
        and m.vertices.mean(0)[1] > edin.HALF_MOON_Y_TOP
        and m.vertices.mean(0)[0] > edin.HALF_MOON_CENTER[0]
    ]
    if len(cannons) != edin.N_HALF_MOON_CANNONS:
        return False

    # Check all 6 carved oak hammerbeam collar ties inside the Great Hall (y > 21.8)
    collars = [
        m for role, m in items
        if role == 'oak'
        and edin.GREAT_HALL_X0 < m.vertices.mean(0)[0] < edin.GREAT_HALL_X1
        and edin.GREAT_HALL_Z0 < m.vertices.mean(0)[2] < edin.GREAT_HALL_Z1
        and m.vertices.mean(0)[1] > 21.8
    ]
    if len(collars) != edin.N_HAMMERBEAMS:
        return False

    # Check St. Margaret's Romanesque Chapel stands on the summit pinnacle
    mx, mz = edin.ST_MARGARET_CENTER
    chapel_stones = [
        m for role, m in items
        if role == 'sandstone'
        and abs(m.vertices.mean(0)[0] - mx) < 4.5
        and abs(m.vertices.mean(0)[2] - mz) < 2.8
        and m.vertices.mean(0)[1] >= edin.SUMMIT_Y
    ]
    if len(chapel_stones) < 30:
        return False

    # Check buried David's Tower vaults exist inside the Half-Moon Battery (y < 11.2, x > 8.0)
    david_vaults = [m for r, m in items if r == 'vault' and m.vertices.mean(0)[0] > 8.0 and m.vertices[:, 1].max() < 11.5]
    if len(david_vaults) < 20:
        return False
    return True


def test_edinburgh_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('basalt', 'ashlar', 'sandstone', 'blueslate', 'timber', 'oak', 'iron', 'vault', 'marble', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_edinburgh_half_moon_hammerbeams_and_chapel():
    items = _collect_members()
    assert _half_moon_cannons_hammerbeams_and_chapel_intact(items)


def test_edinburgh_negative_missing_half_moon_cannon_detected():
    items = _collect_members()
    assert _half_moon_cannons_hammerbeams_and_chapel_intact(items)
    damaged = []
    removed = False
    for r, m in items:
        if not removed and r == 'iron' and m.vertices.mean(0)[1] > edin.HALF_MOON_Y_TOP:
            removed = True
            continue
        damaged.append((r, m))
    assert removed
    assert not _half_moon_cannons_hammerbeams_and_chapel_intact(damaged)


def test_edinburgh_negative_broken_hammerbeam_truss_detected():
    items = _collect_members()
    assert _half_moon_cannons_hammerbeams_and_chapel_intact(items)
    damaged = []
    removed = False
    for r, m in items:
        if not removed and r == 'oak' and m.vertices.mean(0)[1] > 21.8:
            removed = True
            continue
        damaged.append((r, m))
    assert removed
    assert not _half_moon_cannons_hammerbeams_and_chapel_intact(damaged)
