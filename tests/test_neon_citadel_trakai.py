"""Structural verification and negative damage tests for Trakai Island Castle."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_trakai as trak
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('trakai')())


def _twin_bridges_towers_and_donjon_intact(items) -> bool:
    """Verify lake footbridge, internal drawbridge, 3 circular Fore-Castle towers, Donjon spire & timber galleries."""
    # Check Donjon gilded spire reaches >= 34.5m
    gold_max_y = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_max_y < trak.DONJON_APEX_Y - 0.5:
        return False

    # Check all 3 circular Baltic Fore-Castle artillery towers stand full height
    for cx, cz, r, yt in trak.FORE_TOWERS:
        t_stones = [
            m.vertices[:, 1].max()
            for role, m in items
            if role == 'terracotta'
            and np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < r + 0.6
        ]
        if len(t_stones) < 30 or max(t_stones) < yt + 7.5:
            return False

    # Check both bridges: south shore timber bridge & internal moat drawbridge
    shore_planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'oak' and trak.SHORE_BRIDGE_Z0 - 0.3 <= m.vertices.mean(0)[2] <= trak.SHORE_BRIDGE_Z1 + 0.3
    ]
    if len(shore_planks) < 6:
        return False
    draw_planks = [
        m for r, m in items
        if r == 'oak' and trak.INNER_DRAWBRIDGE_Z0 - 0.2 <= m.vertices.mean(0)[2] <= trak.INNER_DRAWBRIDGE_Z1 + 0.2
    ]
    if len(draw_planks) < 9:
        return False

    # Check two-tier oak timber courtyard galleries (hoard & timber panels at z in [11, 23])
    galleries = [m for r, m in items if r == 'hoard' and 11.0 <= m.vertices.mean(0)[2] <= 23.5]
    if len(galleries) < 4:
        return False
    return True


def test_trakai_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'darkstone', 'brick', 'terracotta', 'plaster', 'oak', 'timber', 'hoard', 'iron', 'voussoir', 'stair', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_trakai_bridges_donjon_and_timber_galleries():
    items = _collect_members()
    assert _twin_bridges_towers_and_donjon_intact(items)


def test_trakai_negative_severed_internal_drawbridge_detected():
    items = _collect_members()
    assert _twin_bridges_towers_and_donjon_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'oak' and trak.INNER_DRAWBRIDGE_Z0 - 0.2 <= m.vertices.mean(0)[2] <= trak.INNER_DRAWBRIDGE_Z1 + 0.2)
    ]
    assert not _twin_bridges_towers_and_donjon_intact(damaged)


def test_trakai_negative_collapsed_forecastle_tower_detected():
    items = _collect_members()
    assert _twin_bridges_towers_and_donjon_intact(items)
    cx, cz, r, _ = trak.FORE_TOWERS[0]
    damaged = [
        (role, m) for role, m in items
        if not (role == 'terracotta' and np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < r + 0.6)
    ]
    assert not _twin_bridges_towers_and_donjon_intact(damaged)
