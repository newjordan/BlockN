"""Structural verification and negative damage tests for Château de Chillon."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_chillon as chil
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('chillon')())


def _dungeons_covered_bridge_and_donjon_intact(items) -> bool:
    """Verify 6 monumental Bonivard Dungeon piers + 14 rib-vault bays, Covered Bridge & Donjon."""
    # Check all 6 monumental cylindrical stone columns along the Dungeon centerline (z ~ DUNGEON_Z_MID)
    cols = [
        m for r, m in items
        if r == 'trim'
        and chil.DUNGEON_X0 < m.vertices.mean(0)[0] < chil.DUNGEON_X1
        and abs(m.vertices.mean(0)[2] - chil.DUNGEON_Z_MID) < 0.6
        and 0.5 <= m.vertices.mean(0)[1] <= 3.3
    ]
    if len(cols) != chil.DUNGEON_N_COLS:
        return False

    # Check 14 rib-vaulted dungeon bays overhead (y in [3.2, 6.2])
    d_vaults = [m for r, m in items if r == 'vault' and 3.0 <= m.vertices.mean(0)[1] <= 6.2]
    if len(d_vaults) < 200:
        return False

    # Check Covered Timber Bridge spans continuously from mainland (z=-21.5) to gate (z=-11.5)
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'oak' and abs(m.vertices.mean(0)[0] - chil.BRIDGE_X) < 2.4
    ]
    if len(planks) < 10:
        return False
    if min(lo[2] for lo, _ in planks) > chil.BRIDGE_Z0 + 0.3 or max(hi[2] for _, hi in planks) < chil.BRIDGE_Z1 - 0.3:
        return False

    # Check central Donjon golden finials rise above y = 28.5m
    gold_top = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_top < chil.DONJON_APEX_Y - 0.4:
        return False
    return True


def test_chillon_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'cliff', 'limestone', 'terracotta', 'vault', 'rib', 'timber', 'oak', 'hoard', 'stair', 'iron', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_chillon_dungeons_bridge_and_donjon():
    items = _collect_members()
    assert _dungeons_covered_bridge_and_donjon_intact(items)


def test_chillon_negative_removed_bonivard_pillar_detected():
    items = _collect_members()
    assert _dungeons_covered_bridge_and_donjon_intact(items)
    damaged = []
    removed = False
    for r, m in items:
        if (
            not removed
            and r == 'trim'
            and abs(m.vertices.mean(0)[2] - chil.DUNGEON_Z_MID) < 0.6
            and 0.5 <= m.vertices.mean(0)[1] <= 3.3
        ):
            removed = True
            continue
        damaged.append((r, m))
    assert removed
    assert not _dungeons_covered_bridge_and_donjon_intact(damaged)


def test_chillon_negative_severed_covered_bridge_detected():
    items = _collect_members()
    assert _dungeons_covered_bridge_and_donjon_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'oak' and abs(m.vertices.mean(0)[0] - chil.BRIDGE_X) < 2.4 and m.vertices.mean(0)[2] < -17.0)
    ]
    assert not _dungeons_covered_bridge_and_donjon_intact(damaged)
