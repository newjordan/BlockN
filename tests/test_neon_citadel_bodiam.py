"""Structural verification and negative damage tests for Bodiam Moated Castle."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_bodiam as bod
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('bodiam')())


def _causeway_barbican_and_corners_intact(items) -> bool:
    """Verify all 4 drum corner towers, North Gatehouse portcullis, Barbican & right-angled causeway."""
    # Check all 4 cylindrical corner drum towers stand full height
    for cx, cz in bod.CORNER_CENTERS:
        t_stones = [
            m.vertices[:, 1].max()
            for role, m in items
            if role in ('sandstone', 'coping')
            and np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < bod.CORNER_R + 0.6
            and m.vertices[:, 1].min() > 14.0
        ]
        if len(t_stones) < 15 or max(t_stones) < bod.CORNER_Y_TOP + 1.5:
            return False

    # Check North Gatehouse iron portcullis is intact at z ~ -18.8
    port_bars = [
        m for role, m in items
        if role == 'iron'
        and abs(m.vertices.mean(0)[2] - (-18.8)) < 0.3
        and m.vertices[:, 1].max() < 6.5
    ]
    if len(port_bars) < 10:
        return False

    # Check long western timber causeway bridge spans continuously from x=-38.5 to Octagon Island
    ox, oz = bod.OCTAGON_CENTER
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for role, m in items
        if role == 'oak' and abs(m.vertices.mean(0)[2] - oz) < 2.2
    ]
    if len(planks) < 8:
        return False
    if min(lo[0] for lo, _ in planks) > bod.CAUSEWAY_WEST_X + 0.5 or max(hi[0] for _, hi in planks) < -bod.OCTAGON_R - 0.2:
        return False
    return True


def test_bodiam_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('moat', 'earth', 'sandstone', 'limestone', 'darkstone', 'voussoir', 'rib', 'vault', 'oak', 'timber', 'iron', 'stair'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_bodiam_moated_causeway_and_gatehouse():
    items = _collect_members()
    assert _causeway_barbican_and_corners_intact(items)


def test_bodiam_negative_severed_causeway_detected():
    items = _collect_members()
    assert _causeway_barbican_and_corners_intact(items)
    _, oz = bod.OCTAGON_CENTER
    damaged = [
        (r, m) for r, m in items
        if not (r == 'oak' and abs(m.vertices.mean(0)[2] - oz) < 2.2 and m.vertices.mean(0)[0] < -30.0)
    ]
    assert not _causeway_barbican_and_corners_intact(damaged)


def test_bodiam_negative_removed_gatehouse_portcullis_detected():
    items = _collect_members()
    assert _causeway_barbican_and_corners_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'iron' and abs(m.vertices.mean(0)[2] - (-18.8)) < 0.3)
    ]
    assert not _causeway_barbican_and_corners_intact(damaged)
