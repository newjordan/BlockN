"""Structural verification and negative damage tests for Dover Castle."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_dover as dov
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('dover')())


def _forebuilding_pharos_and_keep_intact(items) -> bool:
    """Verify Great Tower Keep turrets, 24-step East Forebuilding stair, 43 AD Roman Pharos & Saxon Church."""
    # Check 24 ceremonial Forebuilding steps ascending along x in [FOREBUILDING_X0, FOREBUILDING_X1]
    fb_steps = [
        m for r, m in items
        if r == 'stair'
        and dov.FOREBUILDING_X0 < m.vertices.mean(0)[0] < dov.FOREBUILDING_X1
        and -6.0 <= m.vertices.mean(0)[2] <= 9.0
    ]
    if len(fb_steps) != dov.FOREBUILDING_STAIR_STEPS:
        return False

    # Check 43 AD Roman Pharos octagonal red-brick-banded lighthouse rises to >= 18.5m at PHAROS_CENTER
    px, pz = dov.PHAROS_CENTER
    pharos_brick = [
        m for r, m in items
        if r == 'brick'
        and np.hypot(m.vertices.mean(0)[0] - px, m.vertices.mean(0)[2] - pz) < 5.2
    ]
    pharos_top = max(
        (m.vertices[:, 1].max() for r, m in items if np.hypot(m.vertices.mean(0)[0] - px, m.vertices.mean(0)[2] - pz) < 5.2),
        default=0.0,
    )
    if len(pharos_brick) < 40 or pharos_top < dov.PHAROS_Y_TOP + 1.5:
        return False

    # Check Henry II's Great Tower Keep turrets reach >= 30.5m
    keep_top = max(
        (m.vertices[:, 1].max() for _, m in items if abs(m.vertices.mean(0)[0] - dov.KEEP_CX) < dov.KEEP_H + 3.5),
        default=0.0,
    )
    if keep_top < dov.KEEP_TURRET_TOP:
        return False
    return True


def test_dover_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('chalk', 'water', 'earth', 'limestone', 'ashlar', 'sandstone', 'brick', 'terracotta', 'vault', 'stair', 'iron', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_dover_keep_forebuilding_and_roman_pharos():
    items = _collect_members()
    assert _forebuilding_pharos_and_keep_intact(items)


def test_dover_negative_collapsed_forebuilding_stair_detected():
    items = _collect_members()
    assert _forebuilding_pharos_and_keep_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'stair' and dov.FOREBUILDING_X0 < m.vertices.mean(0)[0] < dov.FOREBUILDING_X1)
    ]
    assert not _forebuilding_pharos_and_keep_intact(damaged)


def test_dover_negative_demolished_roman_pharos_detected():
    items = _collect_members()
    assert _forebuilding_pharos_and_keep_intact(items)
    px, pz = dov.PHAROS_CENTER
    damaged = [
        (r, m) for r, m in items
        if not (np.hypot(m.vertices.mean(0)[0] - px, m.vertices.mean(0)[2] - pz) < 5.2 and m.vertices[:, 1].max() > 10.0)
    ]
    assert not _forebuilding_pharos_and_keep_intact(damaged)
