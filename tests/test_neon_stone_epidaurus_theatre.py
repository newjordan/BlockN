"""Structural verification and negative damage tests for the Ancient Theatre of Epidaurus."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_epidaurus_theatre as ep
from core.architecture.neon_stone_monuments import builder


def _upper_koilon_is_steeper_than_lower(parts):
    """Verify authentic Polykleitos acoustic geometry: upper 21 rows rise steeper (dy/dr) than lower 34 rows."""
    low_pts, hi_pts = [], []
    for role, m in parts:
        if role not in ('limestone', 'limestone_light', 'limestone_warm'):
            continue
        rm = float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).mean())
        ym = float(m.vertices[:, 1].max())
        if 12.0 <= rm <= 37.5 and ym <= 13.0:
            low_pts.append((rm, ym))
        elif 41.0 <= rm <= 56.0 and ym >= 14.0:
            hi_pts.append((rm, ym))
    if len(low_pts) < 300 or len(hi_pts) < 300:
        return False
    lr, ly = np.array(low_pts).T
    hr, hy = np.array(hi_pts).T
    slope_low = np.polyfit(lr, ly, 1)[0]
    slope_hi = np.polyfit(hr, hy, 1)[0]
    return slope_hi > slope_low + 0.06


def test_acoustic_rake_flattening_damage():
    """Flattening the upper 21 acoustic seating rows must fail the steeper-upper-koilon check."""
    parts = list(ep.acoustic_koilon_bowl())
    assert _upper_koilon_is_steeper_than_lower(parts)
    flattened = []
    for role, m in parts:
        mc = m.copy()
        rm = float(np.hypot(mc.vertices[:, 0], mc.vertices[:, 2]).mean())
        if rm >= 40.5 and role in ('limestone', 'limestone_light', 'limestone_warm'):
            mc.vertices[:, 1] = 14.0 + 0.25 * (mc.vertices[:, 1] - 14.0)
        flattened.append((role, mc))
    assert not _upper_koilon_is_steeper_than_lower(flattened)


def test_epidaurus_theatre_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('epidaurus_theatre')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Greek theatre count, got {total}'
    assert counts['marble_white'] + counts['marble_cream'] >= 400
    assert counts['limestone'] + counts['limestone_light'] + counts['limestone_warm'] >= 800
    assert min_y <= -1.5 and max_y >= 24.0
