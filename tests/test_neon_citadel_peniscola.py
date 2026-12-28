"""Structural verification and negative damage tests for Peñíscola Templar Sea Citadel."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_peniscola as pen
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('peniscola')())


def _templar_vaults_beacon_and_bastions_intact(items) -> bool:
    """Verify 4 stacked pointed Templar barrel vaults (2 lower + 2 upper), Homenaje beacon & coastal cannons."""
    # Check both lower (y < 11.0) and upper (y > 14.0) pointed stone barrel vaults exist in rich masonry count
    lower_v = [m for r, m in items if r == 'vault' and m.vertices[:, 1].max() < 11.2]
    upper_v = [m for r, m in items if r == 'vault' and m.vertices[:, 1].min() > 14.0]
    if len(lower_v) < 100 or len(upper_v) < 100:
        return False

    # Check Torre del Homenaje maritime beacon apex reaches >= 30.2m
    hx, hz = pen.HOMENAJE_CX, pen.HOMENAJE_CZ
    beacon_top = max(
        (m.vertices[:, 1].max() for r, m in items if r == 'gold' and np.hypot(m.vertices.mean(0)[0] - hx, m.vertices.mean(0)[2] - hz) < 2.0),
        default=0.0,
    )
    if beacon_top < pen.BEACON_APEX_Y - 0.4:
        return False

    # Check coastal artillery bastion iron cannons mounted along seaward ramparts
    cannons = [m for r, m in items if r == 'iron']
    if len(cannons) < 4:
        return False
    return True


def test_peniscola_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'cliff', 'sandstone', 'limestone', 'talus', 'vault', 'rib', 'voussoir', 'marble', 'stair', 'iron', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_peniscola_templar_vaults_and_beacon():
    items = _collect_members()
    assert _templar_vaults_beacon_and_bastions_intact(items)


def test_peniscola_negative_collapsed_church_vault_detected():
    items = _collect_members()
    assert _templar_vaults_beacon_and_bastions_intact(items)
    damaged = [(r, m) for r, m in items if not (r == 'vault' and m.vertices[:, 1].min() > 14.0)]
    assert not _templar_vaults_beacon_and_bastions_intact(damaged)


def test_peniscola_negative_extinguished_beacon_tower_detected():
    items = _collect_members()
    assert _templar_vaults_beacon_and_bastions_intact(items)
    hx, hz = pen.HOMENAJE_CX, pen.HOMENAJE_CZ
    damaged = [
        (r, m) for r, m in items
        if not (r == 'gold' and np.hypot(m.vertices.mean(0)[0] - hx, m.vertices.mean(0)[2] - hz) < 2.0)
    ]
    assert not _templar_vaults_beacon_and_bastions_intact(damaged)
