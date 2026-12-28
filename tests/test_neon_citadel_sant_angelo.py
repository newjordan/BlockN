"""Structural verification and negative damage tests for Castel Sant'Angelo."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_sant_angelo as sa
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('sant_angelo')())


def _helical_ramp_bridge_and_archangel_intact(items) -> bool:
    """Verify Hadrian's 360° Helical Roman Ramp, 5-arch Ponte Sant'Angelo with 10 angels, and Archangel crown."""
    # Check 48 continuous helical ramp segments ascending inside the drum (r in [RAMP_R_IN, RAMP_R_OUT])
    ramp_slabs = [
        m for role, m in items
        if role == 'stair'
        and sa.RAMP_R_IN - 0.5 <= np.hypot(m.vertices.mean(0)[0], m.vertices.mean(0)[2]) <= sa.RAMP_R_OUT + 0.5
        and 0.5 <= m.vertices.mean(0)[1] <= sa.RAMP_Y1 + 0.5
    ]
    if len(ramp_slabs) != sa.RAMP_SEGS:
        return False

    # Check all 10 Bernini marble angels (5 pairs along Ponte Sant'Angelo)
    for az in sa.ANGEL_STATUE_ZS:
        for sgn in (-1, 1):
            angels = [
                m for role, m in items
                if role == 'marble'
                and abs(m.vertices.mean(0)[2] - az) < 0.65
                and m.vertices.mean(0)[0] * sgn > 2.5
                and m.vertices[:, 1].max() > 2.5
            ]
            if len(angels) < 2:
                return False

    # Check winged bronze Archangel Michael & gilded sword reach >= 34.8m
    gold_max_y = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_max_y < sa.ANGEL_APEX_Y - 0.4:
        return False
    return True


def test_sant_angelo_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('travertine', 'brick', 'marble', 'terracotta', 'voussoir', 'vault', 'stair', 'copper', 'gold', 'water'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_sant_angelo_helical_ramp_bridge_and_archangel():
    items = _collect_members()
    assert _helical_ramp_bridge_and_archangel_intact(items)


def test_sant_angelo_negative_collapsed_helical_ramp_segment_detected():
    items = _collect_members()
    assert _helical_ramp_bridge_and_archangel_intact(items)
    damaged = []
    removed = False
    for r, m in items:
        if not removed and r == 'stair' and 5.0 <= m.vertices.mean(0)[1] <= 8.0:
            removed = True
            continue
        damaged.append((r, m))
    assert removed
    assert not _helical_ramp_bridge_and_archangel_intact(damaged)


@pytest.mark.parametrize('angel_idx', [0, 2, 4])
def test_sant_angelo_negative_missing_bridge_angel_detected(angel_idx):
    items = _collect_members()
    assert _helical_ramp_bridge_and_archangel_intact(items)
    az = sa.ANGEL_STATUE_ZS[angel_idx]
    damaged = [
        (r, m) for r, m in items
        if not (r == 'marble' and abs(m.vertices.mean(0)[2] - az) < 0.65 and m.vertices.mean(0)[0] > 2.5)
    ]
    assert not _helical_ramp_bridge_and_archangel_intact(damaged)
