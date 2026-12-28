"""Structural verification and negative damage tests for Isfahan Four-Iwan Mosque."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_isfahan_four_iwan as isf
from core.architecture.neon_stone_monuments import builder


def _muqarnas_converges_upward(parts, cx, cy, cz):
    """Verify muqarnas honeycomb tiers step monotonically inward as they rise to the crown."""
    cells = [m for r, m in parts if r.startswith('muqarnas_')]
    if len(cells) < 80:
        return False
    ys = np.array([float(m.vertices[:, 1].mean()) for m in cells])
    low_band = [m for m, y in zip(cells, ys) if y < cy + 2.2]
    high_band = [m for m, y in zip(cells, ys) if y > cy + 6.8]
    if not low_band or not high_band:
        return False
    r_low = max(float(np.hypot(m.vertices[:, 0] - cx, m.vertices[:, 2] - cz).min()) for m in low_band)
    r_high = max(float(np.hypot(m.vertices[:, 0] - cx, m.vertices[:, 2] - cz).min()) for m in high_band)
    return r_low > r_high + 1.5


def test_muqarnas_convergence_damage():
    """Pulling crown muqarnas cells radially outward past the springing ring must fail convergence."""
    parts = list(isf.muqarnas_half_vault(24.5, 11.8, 0.0, 6.2, 9.5, facing='-x', n_tiers=7))
    assert _muqarnas_converges_upward(parts, 24.5, 11.8, 0.0)
    damaged = [(r, m.copy()) for r, m in parts]
    top_idx = max(range(len(damaged)), key=lambda i: float(damaged[i][1].vertices[:, 1].max()))
    damaged[top_idx][1].apply_translation([8.0, 0.0, 0.0])
    assert not _muqarnas_converges_upward(damaged, 24.5, 11.8, 0.0)


def test_isfahan_four_iwan_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    inner_dome_found = False
    outer_dome_found = False
    for role, mesh in builder('isfahan_four_iwan')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        y0, y1 = float(mesh.vertices[:, 1].min()), float(mesh.vertices[:, 1].max())
        min_y = min(min_y, y0)
        max_y = max(max_y, y1)
        xc = float(mesh.vertices[:, 0].mean())
        if abs(xc - isf.DOME_CX) < 3.0:
            if 31.0 < y1 < 35.0:
                inner_dome_found = True
            if 48.0 < y1 < 53.0:
                outer_dome_found = True

    total = sum(counts.values())
    assert total >= 3500, f'expected monumental member count, got {total}'
    assert inner_dome_found and outer_dome_found, 'double-shell sanctuary dome shells missing'
    assert counts['muqarnas_turq'] + counts['muqarnas_cobalt'] + counts['muqarnas_gold'] >= 450
    assert counts['turquoise'] >= 400
    assert min_y < -1.0 and max_y > 55.0
