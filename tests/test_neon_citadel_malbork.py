"""Structural verification and negative damage tests for Malbork Teutonic High Castle."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_malbork as malbork
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('malbork')())


def _dansker_bridge_and_belfry_intact(items) -> bool:
    """Verify 5-arch Dansker covered gallery bridge spans continuously from Dansker to High Castle and Belfry reaches 44m."""
    # Check Belfry Keep gilded cross apex reaches >= 44.0m
    gold_max_y = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_max_y < malbork.KEEP_TOP_Y - 0.5:
        return False

    # Check all 5 pointed brick bridge arches span DANSKER_BRIDGE_X0..DANSKER_BRIDGE_X1 at z = DANSKER_CZ
    bay = (malbork.DANSKER_BRIDGE_X1 - malbork.DANSKER_BRIDGE_X0) / malbork.DANSKER_N_ARCHES
    for k in range(malbork.DANSKER_N_ARCHES):
        xc = malbork.DANSKER_BRIDGE_X0 + (k + 0.5) * bay
        arch_stones = [
            m for r, m in items
            if r in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[0] - xc) < bay * 0.55
            and abs(m.vertices.mean(0)[2] - malbork.DANSKER_CZ) < 2.0
            and 5.8 <= m.vertices.mean(0)[1] <= 9.0
        ]
        if len(arch_stones) < 7:
            return False

    # Check continuous gallery deck floor across the 5-arch bridge
    decks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'flagstone'
        and abs(m.vertices.mean(0)[2] - malbork.DANSKER_CZ) < 1.8
        and 8.5 <= m.vertices.mean(0)[1] <= 9.2
    ]
    if len(decks) < malbork.DANSKER_N_ARCHES:
        return False
    if min(lo[0] for lo, _ in decks) > malbork.DANSKER_BRIDGE_X0 + 0.3 or max(hi[0] for _, hi in decks) < malbork.DANSKER_BRIDGE_X1 - 0.3:
        return False
    return True


def test_malbork_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('brick', 'terracotta', 'darkstone', 'plaster', 'trim', 'voussoir', 'keystone', 'flagstone', 'stair', 'copper', 'gold', 'moat'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_malbork_dansker_bridge_and_belfry():
    items = _collect_members()
    assert _dansker_bridge_and_belfry_intact(items)


@pytest.mark.parametrize('arch_idx', [0, 2, 4])
def test_malbork_negative_collapsed_dansker_arch_detected(arch_idx):
    items = _collect_members()
    assert _dansker_bridge_and_belfry_intact(items)
    bay = (malbork.DANSKER_BRIDGE_X1 - malbork.DANSKER_BRIDGE_X0) / malbork.DANSKER_N_ARCHES
    xc = malbork.DANSKER_BRIDGE_X0 + (arch_idx + 0.5) * bay
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[0] - xc) < bay * 0.55
            and abs(m.vertices.mean(0)[2] - malbork.DANSKER_CZ) < 2.0
        )
    ]
    assert not _dansker_bridge_and_belfry_intact(damaged)


def test_malbork_negative_toppled_belfry_cross_detected():
    items = _collect_members()
    assert _dansker_bridge_and_belfry_intact(items)
    damaged = [(r, m) for r, m in items if not (r == 'gold' and m.vertices[:, 1].max() > 40.0)]
    assert not _dansker_bridge_and_belfry_intact(damaged)
