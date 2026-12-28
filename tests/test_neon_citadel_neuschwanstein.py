"""Structural verification and negative damage tests for Schloss Neuschwanstein."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_neuschwanstein as neu
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('neuschwanstein')())


def _palas_spires_throne_hall_and_gatehouse_intact(items) -> bool:
    """Verify Palas spires, Red-Brick Gatehouse, Square Watch Tower & Byzantine Throne Hall."""
    # 1. Twin soaring Palas spire towers & golden finials rising above y = 37m
    gold_top = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_top < 38.0:
        return False

    # 2. Red-brick East Gatehouse masonry present at x in [GATE_X0, GATE_X1]
    brick_gate = [
        m for r, m in items
        if r == 'brick' and neu.GATE_X0 - 1.0 <= m.vertices.mean(0)[0] <= neu.GATE_X1 + 1.0
    ]
    if len(brick_gate) < 120:
        return False

    # 3. Byzantine Throne Hall gilded apse half-dome & 9-step marble dais inside West Palas
    apse_gold = [
        m for r, m in items
        if r == 'gold'
        and neu.THRONE_X0 - 1.5 <= m.vertices.mean(0)[0] <= neu.THRONE_APSE_X + 1.5
        and m.vertices.mean(0)[1] >= 16.5
    ]
    if len(apse_gold) < 30:
        return False

    dais_steps = [
        m for r, m in items
        if r == 'marble'
        and -18.0 <= m.vertices.mean(0)[0] <= -13.0
        and neu.THRONE_FLOOR_Y <= m.vertices.mean(0)[1] <= neu.THRONE_FLOOR_Y + 2.5
    ]
    if len(dais_steps) < 9:
        return False

    # 4. Square Watch Tower cantilevered crown intact at (WATCH_CX, WATCH_CZ)
    watch_corbels = [
        m for r, m in items
        if r == 'corbel'
        and hypot(m.vertices.mean(0)[0] - neu.WATCH_CX, m.vertices.mean(0)[2] - neu.WATCH_CZ) < 5.5
    ]
    if len(watch_corbels) < 30:
        return False

    return True


def test_neuschwanstein_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'cliff', 'bedrock', 'earth', 'limestone', 'brick', 'slate',
        'marble', 'gold', 'copper', 'vault', 'rib', 'stair', 'timber', 'oak',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_neuschwanstein_spires_throne_hall_and_gatehouse():
    items = _collect_members()
    assert _palas_spires_throne_hall_and_gatehouse_intact(items)


def test_neuschwanstein_negative_removed_throne_apse_detected():
    items = _collect_members()
    assert _palas_spires_throne_hall_and_gatehouse_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'gold'
            and neu.THRONE_X0 - 1.5 <= m.vertices.mean(0)[0] <= neu.THRONE_APSE_X + 1.5
            and m.vertices.mean(0)[1] >= 16.5
        )
    ]
    assert not _palas_spires_throne_hall_and_gatehouse_intact(damaged)


def test_neuschwanstein_negative_removed_red_brick_gatehouse_detected():
    items = _collect_members()
    assert _palas_spires_throne_hall_and_gatehouse_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'brick' and neu.GATE_X0 - 1.0 <= m.vertices.mean(0)[0] <= neu.GATE_X1 + 1.0)
    ]
    assert not _palas_spires_throne_hall_and_gatehouse_intact(damaged)
