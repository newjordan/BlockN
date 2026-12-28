"""Structural verification and negative damage tests for Krak des Chevaliers."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_krak_des_chevaliers as kk
from core.architecture.neon_stone_monuments import builder


def _glacis_batters_inward(parts):
    """Verify the Inner Citadel glacis ('The Mountain') slopes strongly inward from base to y=9 m."""
    glacis = [m for r, m in parts if r in ('glacis', 'glacis_light')]
    if len(glacis) < 150:
        return False
    low_r = np.mean([float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).max())
                     for m in glacis if float(m.vertices[:, 1].mean()) < 2.2])
    hi_r = np.mean([float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).max())
                    for m in glacis if 6.8 <= float(m.vertices[:, 1].mean()) <= 9.2])
    return (low_r - hi_r) >= 4.0


def test_glacis_undercut_damage():
    """Undercutting the base of the sloped Glacis talus must fail the inward-batter check."""
    parts = list(kk.inner_citadel_glacis_and_keeps())
    assert _glacis_batters_inward(parts)
    damaged = []
    for role, m in parts:
        mc = m.copy()
        if role in ('glacis', 'glacis_light') and float(mc.vertices[:, 1].mean()) < 2.2:
            mc.vertices[:, 0] *= 0.72
            mc.vertices[:, 2] *= 0.72
        damaged.append((role, mc))
    assert not _glacis_batters_inward(damaged)


def test_krak_des_chevaliers_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('krak_des_chevaliers')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental fortress stone count, got {total}'
    assert counts['glacis'] + counts['glacis_light'] >= 250
    assert counts['gothic_stone'] >= 120
    assert counts['moat_water'] >= 8
    assert min_y <= -4.0 and max_y >= 29.0
