"""Structural verification and negative damage tests for Conwy Castle (North Wales)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_conwy as con
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('conwy')())


def _eight_towers_four_turrets_and_five_great_hall_arches_intact(items) -> bool:
    """Verify all 8 drum towers, 4 soaring Inner Ward watch turrets, 5 Great Hall diaphragm arches & drawbridge."""
    # 1. All 8 colossal drum towers have machicolated corbel crowns intact
    for cx, cz, has_turret in con.EIGHT_TOWERS:
        corbels = [
            m for r, m in items
            if r == 'corbel'
            and hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < con.TOWER_R_TOP + 1.5
            and m.vertices.mean(0)[1] > con.TOWER_TOP_Y - 1.5
        ]
        if len(corbels) < 30:
            return False
        if has_turret:
            # Verify soaring secondary cylindrical watch turret rising above TOWER_TOP_Y + 5m
            turret_stones = [
                m for r, m in items
                if r == 'gritstone'
                and hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < con.TOWER_R_TOP + 1.0
                and m.vertices.mean(0)[1] > con.TOWER_TOP_Y + 4.0
            ]
            if len(turret_stones) < 40:
                return False

    # 2. All 5 iconic transverse Great Hall diaphragm arches intact at GREAT_HALL_ARCH_XS
    for ax in con.GREAT_HALL_ARCH_XS:
        arch_stones = [
            m for r, m in items
            if r in ('trim', 'keystone')
            and abs(m.vertices.mean(0)[0] - ax) < 0.8
            and abs(m.vertices.mean(0)[2] - con.GREAT_HALL_Z_MID) < 4.0
            and m.vertices.mean(0)[1] > 8.6
        ]
        if len(arch_stones) < 10:
            return False

    # 3. West Barbican timber drawbridge continuously spans BRIDGE_X0 .. BRIDGE_X1
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'oak' and m.vertices.mean(0)[0] < -28.0
    ]
    if len(planks) < 10:
        return False
    if min(lo[0] for lo, _ in planks) > con.BRIDGE_X0 + 0.4 or max(hi[0] for _, hi in planks) < con.BRIDGE_X1 - 0.4:
        return False

    return True


def test_conwy_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'water', 'earth', 'slate_rock', 'cliff', 'gritstone', 'trim',
        'vault', 'rib', 'stair', 'timber', 'oak', 'iron', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_conwy_eight_towers_turrets_and_great_hall_arches():
    items = _collect_members()
    assert _eight_towers_four_turrets_and_five_great_hall_arches_intact(items)


def test_conwy_negative_collapsed_great_hall_arch_detected():
    items = _collect_members()
    assert _eight_towers_four_turrets_and_five_great_hall_arches_intact(items)
    target_x = con.GREAT_HALL_ARCH_XS[2]
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('trim', 'keystone')
            and abs(m.vertices.mean(0)[0] - target_x) < 0.8
            and m.vertices.mean(0)[1] > 8.6
        )
    ]
    assert not _eight_towers_four_turrets_and_five_great_hall_arches_intact(damaged)


def test_conwy_negative_removed_kings_watch_turret_detected():
    items = _collect_members()
    assert _eight_towers_four_turrets_and_five_great_hall_arches_intact(items)
    cx, cz, _ = con.EIGHT_TOWERS[3]
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'gritstone'
            and hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < con.TOWER_R_TOP + 1.0
            and m.vertices.mean(0)[1] > con.TOWER_TOP_Y + 4.0
        )
    ]
    assert not _eight_towers_four_turrets_and_five_great_hall_arches_intact(damaged)
