"""Structural verification and negative damage tests for the Alhambra Citadel."""
from __future__ import annotations

from collections import Counter
from math import cos, sin, tau
import numpy as np
import pytest

from core.architecture import neon_citadel_alhambra as alh
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('alhambra')())


def _fountain_lions_and_colonnade_intact(items) -> bool:
    """Verify 12 sculpted lions ring the central fountain, marble shafts ring the court, and Torre de la Vela stands."""
    cx, cz = alh.LIONS_CX, alh.LIONS_CZ
    # Verify all 12 radiating alabaster lions around the central fountain at radius ~ 1.18m
    for k in range(alh.N_LIONS):
        am = (k + 0.5) * tau / alh.N_LIONS
        lx, lz = cx + 1.18 * cos(am), cz + 1.18 * sin(am)
        lion_parts = [
            m for role, m in items
            if role in ('marble', 'trim')
            and np.hypot(m.vertices.mean(0)[0] - lx, m.vertices.mean(0)[2] - lz) < 0.42
            and 0.15 <= m.vertices.mean(0)[1] <= 1.05
        ]
        if len(lion_parts) < 2:
            return False

    # Verify abundant slender Macael marble colonnettes framing the Court of the Lions (>= 80 shafts)
    shafts = [
        m for role, m in items
        if role == 'marble'
        and abs(m.vertices.mean(0)[0] - cx) <= alh.LIONS_HX + 0.8
        and abs(m.vertices.mean(0)[2] - cz) <= alh.LIONS_HZ + 0.8
        and m.vertices[:, 1].max() >= 3.0
    ]
    if len(shafts) < 80:
        return False

    # Verify Torre de la Vela watchtower reaches >= 25m on the western Alcazaba prow
    vela_top = max(
        (m.vertices[:, 1].max() for _, m in items if np.hypot(m.vertices.mean(0)[0] - alh.VELA_CX, m.vertices.mean(0)[2] - alh.VELA_CZ) < 6.0),
        default=0.0,
    )
    if vela_top < alh.VELA_Y_TOP + 2.0:
        return False
    return True


def test_alhambra_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('tapial', 'sandstone', 'marble', 'plaster', 'terracotta', 'gold', 'water', 'cliff', 'stair'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_alhambra_court_of_the_lions_and_alcazaba():
    items = _collect_members()
    assert _fountain_lions_and_colonnade_intact(items)


@pytest.mark.parametrize('lion_idx', [0, 5, 11])
def test_alhambra_negative_missing_fountain_lion_detected(lion_idx):
    items = _collect_members()
    assert _fountain_lions_and_colonnade_intact(items)
    am = (lion_idx + 0.5) * tau / alh.N_LIONS
    lx, lz = alh.LIONS_CX + 1.18 * cos(am), alh.LIONS_CZ + 1.18 * sin(am)
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('marble', 'trim')
            and np.hypot(m.vertices.mean(0)[0] - lx, m.vertices.mean(0)[2] - lz) < 0.42
            and 0.15 <= m.vertices.mean(0)[1] <= 1.05
        )
    ]
    assert not _fountain_lions_and_colonnade_intact(damaged)


def test_alhambra_negative_collapsed_vela_belfry_detected():
    items = _collect_members()
    assert _fountain_lions_and_colonnade_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            np.hypot(m.vertices.mean(0)[0] - alh.VELA_CX, m.vertices.mean(0)[2] - alh.VELA_CZ) < 6.0
            and m.vertices[:, 1].max() > alh.VELA_Y_TOP + 1.0
        )
    ]
    assert not _fountain_lions_and_colonnade_intact(damaged)
