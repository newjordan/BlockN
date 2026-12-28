"""Structural verification and negative damage tests for Alhambra Court of the Lions."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_alhambra_lions as al
from core.architecture.neon_stone_monuments import builder


def _star_muqarnas_dome_converges(parts, cx, cz):
    """Verify the 8-pointed star honeycomb muqarnas vault steps radially inward as it ascends."""
    cells = [m for r, m in parts if r.startswith('muqarnas_')]
    if len(cells) < 120:
        return False
    low = [m for m in cells if float(m.vertices[:, 1].mean()) < 11.4]
    high = [m for m in cells if float(m.vertices[:, 1].mean()) > 14.2]
    if not low or not high:
        return False
    r_low = np.mean([float(np.hypot(m.vertices[:, 0] - cx, m.vertices[:, 2] - cz).mean()) for m in low])
    r_high = np.mean([float(np.hypot(m.vertices[:, 0] - cx, m.vertices[:, 2] - cz).mean()) for m in high])
    return r_low > r_high + 1.5


def test_star_muqarnas_collapse_damage():
    """Flaring the crown muqarnas star tiers radially outward must fail dome convergence."""
    parts = list(al.star_muqarnas_lantern_dome(0.0, al.DOS_HERMANAS_CZ, 7.2, half_w=4.4, rise=8.2))
    assert _star_muqarnas_dome_converges(parts, 0.0, al.DOS_HERMANAS_CZ)
    damaged = []
    for r, m in parts:
        mc = m.copy()
        if r.startswith('muqarnas_') and float(mc.vertices[:, 1].mean()) > 14.0:
            mc.vertices[:, 0] *= 4.0
            mc.vertices[:, 2] = al.DOS_HERMANAS_CZ + (mc.vertices[:, 2] - al.DOS_HERMANAS_CZ) * 4.0
        damaged.append((r, mc))
    assert not _star_muqarnas_dome_converges(damaged, 0.0, al.DOS_HERMANAS_CZ)


def test_alhambra_lions_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('alhambra_lions')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Alhambra member count, got {total}'
    assert counts['muqarnas_ivory'] + counts['muqarnas_gold'] + counts['muqarnas_blue'] >= 300
    assert min_y < -1.0 and max_y > 16.5
