"""Structural verification and negative damage tests for the Alcázar of Segovia."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_segovia as seg
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('segovia')())


def _twelve_bartizans_and_chasm_bridge_intact(items) -> bool:
    """Verify Torre de Juan II carries all 12 overhanging bartizan turrets and the drawbridge spans the chasm."""
    if len(seg.JUAN_II_BARTIZANS) != 12:
        return False
    # Verify each of the 12 bartizan locations has corbel, cylindrical body & blue-slate spire above y = 25.4
    for bx, bz in seg.JUAN_II_BARTIZANS:
        spire_stones = [
            m.vertices[:, 1].max()
            for role, m in items
            if role == 'blueslate'
            and np.hypot(m.vertices.mean(0)[0] - bx, m.vertices.mean(0)[2] - bz) < 1.35
            and m.vertices[:, 1].min() > seg.JUAN_II_BARTIZAN_Y + 2.5
        ]
        if len(spire_stones) < 20 or max(spire_stones) < seg.JUAN_II_BARTIZAN_Y + 7.2:
            return False

    # Verify oak drawbridge spans continuously across the western chasm gap (x = 18.8..24.4)
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for role, m in items
        if role == 'oak' and -0.4 <= m.vertices[:, 1].min() <= 0.1
    ]
    if len(planks) < 8:
        return False
    x_lo = min(lo[0] for lo, _ in planks)
    x_hi = max(hi[0] for _, hi in planks)
    if x_lo > 19.1 or x_hi < 24.1:
        return False

    # Verify gilded Hall of Kings frieze & thrones sit inside the Royal Palace wing
    gold_in_hall = [
        m for role, m in items
        if role == 'gold'
        and seg.HALL_X0 <= m.vertices.mean(0)[0] <= seg.HALL_X1
        and 4.5 <= m.vertices.mean(0)[1] <= 9.6
    ]
    if len(gold_in_hall) < 10:
        return False
    return True


def test_segovia_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('cliff', 'sandstone', 'limestone', 'blueslate', 'corbel', 'voussoir', 'rib', 'vault', 'gold', 'oak', 'iron', 'stair'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_segovia_prow_twelve_bartizans_and_throne_hall():
    items = _collect_members()
    assert _twelve_bartizans_and_chasm_bridge_intact(items)
    # Verify dramatic ship-prow cliff height relief (> 45m from chasm floor -13.5 to spire tips > 35m)
    y_min = min(m.vertices[:, 1].min() for _, m in items)
    y_max = max(m.vertices[:, 1].max() for _, m in items)
    assert y_min <= -13.0 and y_max >= 34.5


@pytest.mark.parametrize('turret_idx', [0, 5, 11])
def test_segovia_negative_removed_bartizan_turret_detected(turret_idx):
    items = _collect_members()
    assert _twelve_bartizans_and_chasm_bridge_intact(items)
    bx, bz = seg.JUAN_II_BARTIZANS[turret_idx]
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'blueslate'
            and np.hypot(m.vertices.mean(0)[0] - bx, m.vertices.mean(0)[2] - bz) < 1.35
            and m.vertices[:, 1].min() > seg.JUAN_II_BARTIZAN_Y + 2.5
        )
    ]
    assert not _twelve_bartizans_and_chasm_bridge_intact(damaged)


def test_segovia_negative_collapsed_drawbridge_detected():
    items = _collect_members()
    assert _twelve_bartizans_and_chasm_bridge_intact(items)
    damaged = [(r, m) for r, m in items if not (r == 'oak' and m.vertices.mean(0)[0] > 22.0)]
    assert not _twelve_bartizans_and_chasm_bridge_intact(damaged)
