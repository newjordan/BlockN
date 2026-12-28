"""Structural verification and negative damage tests for Taj Mahal & Charbagh."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_taj_charbagh as taj
from core.architecture.neon_stone_monuments import builder


def _onion_dome_bulges_beyond_drum(parts):
    """Verify the outer bulbous onion dome swells radially outward beyond the cylindrical drum."""
    outer = [
        m for r, m in parts
        if r.startswith('marble')
        and m.vertices[:, 1].min() >= taj.DRUM_TOP_Y - 0.1
        and m.vertices[:, 1].max() <= 62.0
        and np.hypot(m.vertices[:, 0].mean(), m.vertices[:, 2].mean()) < 14.0
    ]
    if len(outer) < 200:
        return False
    pts = np.vstack([m.vertices for m in outer])
    r_max = float(np.hypot(pts[:, 0], pts[:, 2]).max())
    return r_max > taj.DRUM_R + 1.0


def test_onion_dome_bulge_damage():
    """Compressing the outer onion dome radially inward below the drum radius must fail bulbous profile check."""
    parts = list(taj._interior_cenotaph_hall_and_double_dome())
    assert _onion_dome_bulges_beyond_drum(parts)
    damaged = []
    for r, m in parts:
        mc = m.copy()
        if mc.vertices[:, 1].min() >= taj.DRUM_TOP_Y - 0.1:
            mc.vertices[:, [0, 2]] *= 0.72
        damaged.append((r, mc))
    assert not _onion_dome_bulges_beyond_drum(damaged)


def test_taj_charbagh_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    inner_dome_ok = False
    outer_dome_ok = False
    for role, mesh in builder('taj_charbagh')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        y0, y1 = float(mesh.vertices[:, 1].min()), float(mesh.vertices[:, 1].max())
        min_y = min(min_y, y0)
        max_y = max(max_y, y1)
        rc = float(np.hypot(mesh.vertices[:, 0].mean(), mesh.vertices[:, 2].mean()))
        if rc < 9.5 and 30.0 < y1 < 35.5:
            inner_dome_ok = True
        if rc < 11.8 and 56.0 < y1 < 62.0:
            outer_dome_ok = True

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental member count, got {total}'
    assert inner_dome_ok and outer_dome_ok, 'double-shell inner/outer onion dome missing'
    assert counts['jali'] >= 30
    assert counts['gold'] >= 20
    assert min_y < -2.0 and max_y > 68.0
