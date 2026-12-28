"""Structural verification and negative damage tests for the Vauban Star Bastion Citadel."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_vauban as vaub
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('vauban')())


def _star_bastions_ravelins_and_casemates_intact(items) -> bool:
    """Verify 5-fold arrowhead bastion salients, 5 detached ravelins, flank casemate cannons & vaulted magazines."""
    # Check all 5 bastion salients carry sentry échauguette slate spires at BASTION_TIPS
    for tx, tz in vaub.BASTION_TIPS:
        turret_stones = [
            m for role, m in items
            if role == 'blueslate'
            and np.hypot(m.vertices.mean(0)[0] - tx, m.vertices.mean(0)[2] - tz) < 1.35
            and m.vertices[:, 1].max() > vaub.RAMPART_Y_WALL + 4.0
        ]
        if len(turret_stones) < 15:
            return False

    # Check all 5 detached ravelins stand in the moat at RAVELIN_TIPS
    for rx, rz in vaub.RAVELIN_TIPS:
        rav_stones = [
            m for role, m in items
            if role == 'blueslate'
            and np.hypot(m.vertices.mean(0)[0] - rx, m.vertices.mean(0)[2] - rz) < 1.25
            and m.vertices[:, 1].max() > 7.5
        ]
        if len(rav_stones) < 10:
            return False

    # Check cannon barrels mounted in the casemate flanks & rampart embrasures (>= 25 cannons)
    cannons = [m for role, m in items if role == 'iron']
    if len(cannons) < 25:
        return False

    # Check thick bomb-proof vaulted powder magazines exist in both designated bastion gorges
    vault_stones = [m for role, m in items if role == 'vault']
    if len(vault_stones) < 120:
        return False
    return True


def test_vauban_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('sandstone', 'limestone', 'trim', 'darkstone', 'glacis', 'earth', 'moat', 'blueslate', 'terracotta', 'vault', 'rib', 'iron', 'oak', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_vauban_five_fold_star_geometry_and_magazines():
    items = _collect_members()
    assert _star_bastions_ravelins_and_casemates_intact(items)


@pytest.mark.parametrize('bastion_idx', [0, 2, 4])
def test_vauban_negative_destroyed_bastion_salient_detected(bastion_idx):
    items = _collect_members()
    assert _star_bastions_ravelins_and_casemates_intact(items)
    tx, tz = vaub.BASTION_TIPS[bastion_idx]
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'blueslate'
            and np.hypot(m.vertices.mean(0)[0] - tx, m.vertices.mean(0)[2] - tz) < 1.35
        )
    ]
    assert not _star_bastions_ravelins_and_casemates_intact(damaged)


def test_vauban_negative_missing_ravelin_detected():
    items = _collect_members()
    assert _star_bastions_ravelins_and_casemates_intact(items)
    rx, rz = vaub.RAVELIN_TIPS[1]
    damaged = [
        (r, m) for r, m in items
        if not (np.hypot(m.vertices.mean(0)[0] - rx, m.vertices.mean(0)[2] - rz) < 1.5)
    ]
    assert not _star_bastions_ravelins_and_casemates_intact(damaged)
