"""Structural verification and negative damage tests for the Tower of London."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_tower_of_london as tol
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('tower_of_london')())


def _white_tower_cupolas_and_traitors_gate_intact(items) -> bool:
    """Verify all 4 White Tower ogee cupolas, St. John's Chapel arcade & wide Traitors' Gate water-arch."""
    # Check all 4 White Tower corner turret ogee cupolas & gilded weathervanes rise above y = 32.0m
    for tx, tz, _ in tol.WHITE_TURRETS:
        vanes = [
            m.vertices[:, 1].max()
            for role, m in items
            if role == 'gold'
            and np.hypot(m.vertices.mean(0)[0] - tx, m.vertices.mean(0)[2] - tz) < 2.2
        ]
        if not vanes or max(vanes) < tol.WHITE_CUPOLA_APEX_Y - 1.0:
            return False

    # Check wide single-span Traitors' Gate water-arch voussoirs at z ~ -26.5
    t_arch = [
        m for role, m in items
        if role in ('voussoir', 'keystone')
        and abs(m.vertices.mean(0)[2] - tol.TRAITORS_GATE_Z) < 1.0
        and abs(m.vertices.mean(0)[0]) < 6.0
        and m.vertices.mean(0)[1] < 4.5
    ]
    if len(t_arch) < 15:
        return False

    # Check Traitors' Gate iron water-portcullis above the Thames barge basin
    t_port = [
        m for role, m in items
        if role == 'iron' and abs(m.vertices.mean(0)[2] - (tol.TRAITORS_GATE_Z - 1.6)) < 0.35
    ]
    if len(t_port) < 14:
        return False

    # Check St. John's Chapel Romanesque tunnel barrel vault inside White Tower (y > 14.5)
    chapel_vault = [
        m for role, m in items
        if role == 'vault' and m.vertices.mean(0)[0] > 1.5 and m.vertices.mean(0)[1] > 14.5
    ]
    if len(chapel_vault) < 35:
        return False
    return True


def test_tower_of_london_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'limestone', 'trim', 'ashlar', 'darkstone', 'blueslate', 'voussoir', 'vault', 'stair', 'iron', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_tower_of_london_white_tower_and_traitors_gate():
    items = _collect_members()
    assert _white_tower_cupolas_and_traitors_gate_intact(items)


@pytest.mark.parametrize('turret_idx', [0, 2, 3])
def test_tower_of_london_negative_toppled_cupola_detected(turret_idx):
    items = _collect_members()
    assert _white_tower_cupolas_and_traitors_gate_intact(items)
    tx, tz, _ = tol.WHITE_TURRETS[turret_idx]
    damaged = [
        (r, m) for r, m in items
        if not (r == 'gold' and np.hypot(m.vertices.mean(0)[0] - tx, m.vertices.mean(0)[2] - tz) < 2.2)
    ]
    assert not _white_tower_cupolas_and_traitors_gate_intact(damaged)


def test_tower_of_london_negative_removed_traitors_gate_arch_detected():
    items = _collect_members()
    assert _white_tower_cupolas_and_traitors_gate_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r in ('voussoir', 'keystone') and abs(m.vertices.mean(0)[2] - tol.TRAITORS_GATE_Z) < 1.0)
    ]
    assert not _white_tower_cupolas_and_traitors_gate_intact(damaged)
