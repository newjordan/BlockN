"""Structural verification and negative damage tests for Machu Picchu Torreon Precinct."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_machu_picchu_torreon as mp
from core.architecture.neon_stone_monuments import builder


def _solstice_window_open(parts):
    """Verify the curved Torreon wall has an unobstructed trapezoidal June-solstice window aperture."""
    w_ang = -0.22 * np.pi
    for _, m in parts:
        y0, y1 = float(m.vertices[:, 1].min()), float(m.vertices[:, 1].max())
        if y1 <= mp.TORREON_BASE_Y + 1.8 or y0 >= mp.TORREON_BASE_Y + 3.4:
            continue
        dx = m.vertices[:, 0] - mp.TORREON_CX
        dz = m.vertices[:, 2] - mp.TORREON_CZ
        r = np.hypot(dx, dz)
        ang = np.arctan2(dz, dx)
        # Any block whose vertices span the solstice angle inside the curved wall radius blocks the aperture
        if r.max() > 3.5 and r.min() < 4.7:
            a_lo, a_hi = float(ang.min()), float(ang.max())
            if a_lo < w_ang < a_hi and (a_hi - a_lo) < 1.0:
                return False
    return True


def test_solstice_window_blocked_damage():
    """Masonry blocking the curved Torreon's June-solstice window must fail solar aperture verification."""
    parts = list(mp.torreon_and_royal_tomb())
    assert _solstice_window_open(parts)
    from core.architecture.neon_stone_monuments import block
    ang = -0.22 * np.pi
    wx = mp.TORREON_CX + (mp.TORREON_R - 0.45) * np.cos(ang)
    wz = mp.TORREON_CZ + (mp.TORREON_R - 0.45) * np.sin(ang)
    damaged = parts + [('granite', block(wx - 0.5, wx + 0.5, mp.TORREON_BASE_Y + 1.8, mp.TORREON_BASE_Y + 3.4, wz - 0.5, wz + 0.5))]
    assert not _solstice_window_open(damaged)


def test_machu_picchu_torreon_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('machu_picchu_torreon')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Inca ashlar member count, got {total}'
    assert counts['granite'] + counts['granite_light'] + counts['granite_warm'] >= 2500
    assert counts['water'] >= 6
    assert min_y >= -0.1 and max_y > 23.5
