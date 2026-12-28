"""Structural verification and negative damage tests for Stirling Castle (Scotland)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_stirling as stir
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('stirling')())


def _forework_great_hall_hammerbeams_and_palace_intact(items) -> bool:
    """Verify Forework Gatehouse drums + portcullis, Great Hall oak hammerbeam trusses & Royal Palace statues."""
    # 1. Twin Forework Gatehouse drum crowns + iron portcullis at z ~ FOREWORK_Z
    for tx, tz in stir.FOREWORK_TOWERS:
        corbels = [
            m for r, m in items
            if r == 'corbel' and hypot(m.vertices.mean(0)[0] - tx, m.vertices.mean(0)[2] - tz) < 4.5
        ]
        if len(corbels) < 30:
            return False
    iron_bars = [
        m for r, m in items
        if r == 'iron' and abs(m.vertices.mean(0)[2] - stir.FOREWORK_Z) < 3.0
    ]
    if len(iron_bars) < 8:
        return False

    # 2. Great Hall warm golden-ochre harling walls + 7 soaring Oak Hammerbeam Roof Trusses
    harling_blocks = [m for r, m in items if r == 'harling']
    if len(harling_blocks) < 250:
        return False
    truss_timbers = [
        m for r, m in items
        if r == 'timber'
        and stir.GREAT_HALL_X0 <= m.vertices.mean(0)[0] <= stir.GREAT_HALL_X1
        and m.vertices.mean(0)[1] >= 13.0
    ]
    if len(truss_timbers) < 35:
        return False

    # 3. King James V Royal Palace Renaissance sculpted royal statues on baluster pedestals
    palace_statues = [
        m for r, m in items
        if r == 'gold'
        and abs(m.vertices.mean(0)[0] - (stir.PALACE_X1 + 0.58)) < 0.8
        and 5.5 <= m.vertices.mean(0)[1] <= 8.5
    ]
    if len(palace_statues) < 5:
        return False

    return True


def test_stirling_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'earth', 'basalt', 'cliff', 'sandstone', 'harling', 'slate',
        'vault', 'rib', 'stair', 'timber', 'oak', 'iron', 'bronze', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_stirling_forework_great_hall_and_palace():
    items = _collect_members()
    assert _forework_great_hall_hammerbeams_and_palace_intact(items)


def test_stirling_negative_collapsed_hammerbeam_trusses_detected():
    items = _collect_members()
    assert _forework_great_hall_hammerbeams_and_palace_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'timber'
            and stir.GREAT_HALL_X0 <= m.vertices.mean(0)[0] <= stir.GREAT_HALL_X1
            and m.vertices.mean(0)[1] >= 13.0
        )
    ]
    assert not _forework_great_hall_hammerbeams_and_palace_intact(damaged)


def test_stirling_negative_removed_forework_portcullis_detected():
    items = _collect_members()
    assert _forework_great_hall_hammerbeams_and_palace_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'iron' and abs(m.vertices.mean(0)[2] - stir.FOREWORK_Z) < 3.0)
    ]
    assert not _forework_great_hall_hammerbeams_and_palace_intact(damaged)
