"""Structural verification and negative damage tests for Castel del Monte."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_castel_del_monte as cdm
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('castel_del_monte')())


def _octagonal_crown_and_portal_intact(items) -> bool:
    """Verify all 8 octagonal corner towers, 3 internal spiral stairs, and coral-breccia East Portal."""
    # Check all 8 octagonal corner towers rise to TOWER_H + 1.0
    for cx, cz in cdm.TOWER_CENTERS:
        t_stones = [
            m.vertices[:, 1].max()
            for role, m in items
            if role in ('limestone', 'coping', 'trim')
            and np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < cdm.TOWER_R + 0.6
            and m.vertices[:, 1].min() > cdm.MAIN_H + 0.5
        ]
        if len(t_stones) < 12 or max(t_stones) < cdm.TOWER_H + 1.1:
            return False

    # Check 3 designated corner towers contain full helical stone staircases
    for k in cdm.STAIR_TOWERS:
        cx, cz = cdm.TOWER_CENTERS[k]
        steps = [
            m for role, m in items
            if role == 'stair'
            and np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < cdm.TOWER_R
        ]
        if len(steps) < 55:
            return False

    # Check coral-breccia East Classical-Gothic Portal pediment stands proud on East facade (x > 19.5)
    east_coral = [
        m for role, m in items
        if role == 'coral' and m.vertices.mean(0)[0] > 19.2 and abs(m.vertices.mean(0)[2]) < 4.0
    ]
    if len(east_coral) < 15:
        return False

    # Check 16 quadripartite rib-vaulted chambers (8 ground + 8 upper => >= 16 bosses)
    bosses = [
        m for role, m in items
        if role == 'keystone' and 8.0 <= np.hypot(m.vertices.mean(0)[0], m.vertices.mean(0)[2]) <= 18.5
    ]
    if len(bosses) < 16:
        return False
    return True


def test_castel_del_monte_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('limestone', 'quoin', 'trim', 'coping', 'coral', 'voussoir', 'keystone', 'vault', 'rib', 'stair', 'water', 'bedrock'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_castel_del_monte_eight_towers_vaults_and_portal():
    items = _collect_members()
    assert _octagonal_crown_and_portal_intact(items)


@pytest.mark.parametrize('tower_idx', [0, 3, 7])
def test_castel_del_monte_negative_collapsed_tower_crown_detected(tower_idx):
    items = _collect_members()
    assert _octagonal_crown_and_portal_intact(items)
    cx, cz = cdm.TOWER_CENTERS[tower_idx]
    damaged = [
        (r, m) for r, m in items
        if not (
            np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < cdm.TOWER_R + 0.6
            and m.vertices[:, 1].min() > cdm.MAIN_H + 0.5
        )
    ]
    assert not _octagonal_crown_and_portal_intact(damaged)


def test_castel_del_monte_negative_stripped_east_portal_detected():
    items = _collect_members()
    assert _octagonal_crown_and_portal_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'coral' and m.vertices.mean(0)[0] > 19.2 and abs(m.vertices.mean(0)[2]) < 4.0)
    ]
    assert not _octagonal_crown_and_portal_intact(damaged)
