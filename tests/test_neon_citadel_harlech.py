"""Structural verification and negative damage tests for Harlech Concentric Sea-Cliff Castle."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_harlech as harl
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('harlech')())


def _way_from_sea_and_three_portcullises_intact(items) -> bool:
    """Verify the 32-step fortified 'Way from the Sea' cliff stairway and all 3 East Gatehouse portcullises."""
    # Check all 32 stepped treads descending from y=0 down to y=-12 along the western crag (x < -19)
    way_treads = [
        m for role, m in items
        if role == 'stair' and m.vertices.mean(0)[0] < -19.0
    ]
    if len(way_treads) != harl.WAY_STEPS:
        return False
    min_step_y = min(m.vertices[:, 1].min() for m in way_treads)
    if min_step_y > -11.5:
        return False

    # Check all 3 sequential iron portcullises inside the East Gatehouse Keep
    for px in harl.GATE_PORTCULLIS_XS:
        bars = [
            m for role, m in items
            if role == 'iron'
            and abs(m.vertices.mean(0)[0] - px) < 0.30
            and abs(m.vertices.mean(0)[2]) < 2.5
        ]
        if len(bars) < 10:
            return False

    # Check both rear Gatehouse stair turrets rise above y = 26.0m
    for sgn in (-1, 1):
        turr = [
            m.vertices[:, 1].max()
            for role, m in items
            if role in ('ashlar', 'coping')
            and np.hypot(m.vertices.mean(0)[0] - 8.0, m.vertices.mean(0)[2] - sgn * 8.2) < 2.6
            and m.vertices[:, 1].min() > 22.0
        ]
        if len(turr) < 10 or max(turr) < harl.GATE_TURRET_Y_TOP + 1.0:
            return False
    return True


def test_harlech_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'cliff', 'ashlar', 'darkstone', 'sandstone', 'stair', 'iron', 'oak', 'vault', 'voussoir'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_harlech_way_from_sea_and_gatehouse_keep():
    items = _collect_members()
    assert _way_from_sea_and_three_portcullises_intact(items)


@pytest.mark.parametrize('slot_idx', [0, 1, 2])
def test_harlech_negative_removed_portcullis_detected(slot_idx):
    items = _collect_members()
    assert _way_from_sea_and_three_portcullises_intact(items)
    px = harl.GATE_PORTCULLIS_XS[slot_idx]
    damaged = [
        (r, m) for r, m in items
        if not (r == 'iron' and abs(m.vertices.mean(0)[0] - px) < 0.30)
    ]
    assert not _way_from_sea_and_three_portcullises_intact(damaged)


def test_harlech_negative_collapsed_way_from_sea_detected():
    items = _collect_members()
    assert _way_from_sea_and_three_portcullises_intact(items)
    damaged = [(r, m) for r, m in items if not (r == 'stair' and m.vertices.mean(0)[0] < -25.0)]
    assert not _way_from_sea_and_three_portcullises_intact(damaged)
