"""Structural verification and negative damage tests for Caernarfon Castle."""
from __future__ import annotations

from collections import Counter
from math import cos, sin
import numpy as np
import pytest

from core.architecture import neon_citadel_caernarfon as caern
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('caernarfon')())


def _five_portcullises_and_triple_turrets_intact(items) -> bool:
    """Verify King's Gate houses 5 sequential iron portcullises and Eagle Tower carries 3 crown turrets."""
    gx = caern.KINGS_GATE_X
    for pz in caern.KINGS_GATE_PORTCULLIS_ZS:
        bars = [
            m for role, m in items
            if role == 'iron'
            and abs(m.vertices.mean(0)[0] - gx) < caern.KINGS_GATE_HALF_W + 0.2
            and abs(m.vertices.mean(0)[2] - pz) < 0.25
            and m.vertices[:, 1].max() < 6.8
        ]
        if len(bars) < 10:
            return False

    # Verify all three Eagle Tower octagonal turrets rise above EAGLE_TURRET_Y_TOP - 0.5
    ex, ez = caern.EAGLE_CENTER
    r_ring = caern.EAGLE_R - 1.95
    for ang in caern.EAGLE_TURRET_ANGLES:
        tx, tz = ex + r_ring * cos(ang), ez + r_ring * sin(ang)
        turret_stones = [
            m.vertices[:, 1].max()
            for role, m in items
            if role in ('limestone', 'darkstone', 'sandstone', 'coping', 'keystone')
            and np.hypot(m.vertices.mean(0)[0] - tx, m.vertices.mean(0)[2] - tz) < 2.1
            and m.vertices[:, 1].min() > caern.EAGLE_Y_TOP + 1.0
        ]
        if not turret_stones or max(turret_stones) < caern.EAGLE_TURRET_Y_TOP + 1.0:
            return False
    return True


def test_caernarfon_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    # Banded Constantinople masonry MUST contain all three stone bands!
    for required in ('limestone', 'sandstone', 'darkstone', 'trim', 'coping', 'voussoir', 'keystone', 'rib', 'iron', 'stair', 'water', 'moat'):
        assert counts[required] > 0, f'missing architectural role {required}'
    assert counts['sandstone'] > 200 and counts['darkstone'] > 200, 'banded masonry requires rich contrasting stone courses'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_caernarfon_eagle_turrets_and_five_portcullises():
    items = _collect_members()
    assert _five_portcullises_and_triple_turrets_intact(items)


@pytest.mark.parametrize('slot_idx', [0, 2, 4])
def test_caernarfon_negative_removed_portcullis_slot_detected(slot_idx):
    items = _collect_members()
    assert _five_portcullises_and_triple_turrets_intact(items)
    pz = caern.KINGS_GATE_PORTCULLIS_ZS[slot_idx]
    damaged = [
        (r, m) for r, m in items
        if not (r == 'iron' and abs(m.vertices.mean(0)[2] - pz) < 0.25 and m.vertices[:, 1].max() < 6.8)
    ]
    assert not _five_portcullises_and_triple_turrets_intact(damaged)


def test_caernarfon_negative_collapsed_eagle_turret_detected():
    items = _collect_members()
    assert _five_portcullises_and_triple_turrets_intact(items)
    ex, ez = caern.EAGLE_CENTER
    r_ring = caern.EAGLE_R - 1.95
    tx, tz = ex + r_ring * cos(caern.EAGLE_TURRET_ANGLES[0]), ez + r_ring * sin(caern.EAGLE_TURRET_ANGLES[0])
    damaged = [
        (r, m) for r, m in items
        if not (
            np.hypot(m.vertices.mean(0)[0] - tx, m.vertices.mean(0)[2] - tz) < 2.1
            and m.vertices[:, 1].min() > caern.EAGLE_Y_TOP + 1.0
        )
    ]
    assert not _five_portcullises_and_triple_turrets_intact(damaged)
