"""Structural verification and negative damage tests for Sagrada Familia Nativity Facade."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_sagrada_nativity as sf
from core.architecture.neon_stone_monuments import builder


def _bell_towers_taper_parabolically(parts):
    """Verify the four perforated Nativity bell towers taper smoothly upward to mosaic pinnacles (>57 m)."""
    low_r, hi_r = [], []
    max_y = -np.inf
    for role, m in parts:
        max_y = max(max_y, float(m.vertices[:, 1].max()))
        ym = float(m.vertices[:, 1].mean())
        # Measure radial half-width around the inner tower centered at (4.2, +6.0)
        cx, cz = float(m.vertices[:, 0].mean()), float(m.vertices[:, 2].mean())
        d = np.hypot(cx - 4.2, cz - 6.0)
        if d > 3.6 or role == 'sandstone_dark' and d < 0.5:
            continue
        rmax = float(np.hypot(m.vertices[:, 0] - 4.2, m.vertices[:, 2] - 6.0).max())
        if 12.0 <= ym <= 16.0:
            low_r.append(rmax)
        elif 44.0 <= ym <= 49.0:
            hi_r.append(rmax)
    if not low_r or not hi_r or max_y < 57.5:
        return False
    return float(np.max(low_r)) > float(np.max(hi_r)) + 0.90


def test_tower_flare_damage():
    """Flaring the upper parabolic bell tower outward must fail the catenary-taper verification."""
    parts = list(sf.nativity_facade_and_four_towers())
    assert _bell_towers_taper_parabolically(parts)
    damaged = []
    for role, m in parts:
        mc = m.copy()
        if float(mc.vertices[:, 1].mean()) >= 42.0:
            mc.vertices[:, 0] = 4.2 + (mc.vertices[:, 0] - 4.2) * 2.2
            mc.vertices[:, 2] = 6.0 + (mc.vertices[:, 2] - 6.0) * 2.2
        damaged.append((role, mc))
    assert not _bell_towers_taper_parabolically(damaged)


def test_sagrada_nativity_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('sagrada_nativity')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Gaudi masonry count, got {total}'
    assert counts['gold_mosaic'] >= 60
    assert counts['porphyry_col'] >= 30
    assert counts['cypress_green'] >= 3
    assert min_y <= -1.0 and max_y >= 58.0
