"""Structural verification and negative damage tests for Petra Al-Khazneh."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_petra_khazneh as pk
from core.architecture.neon_stone_monuments import builder


def _chamber_void_clear(parts):
    """Verify the deep rock-cut central ceremonial chamber behind the facade is truly excavated."""
    # Chamber interior box: x in (-5.5, 5.5), y in (2.5, 13.0), z in (6.0, 18.0)
    lo_box = np.array([-5.5, 2.5, 6.0])
    hi_box = np.array([5.5, 13.0, 18.0])
    for _, m in parts:
        mlo, mhi = m.vertices.min(axis=0), m.vertices.max(axis=0)
        if (np.minimum(mhi, hi_box) - np.maximum(mlo, lo_box) > 1e-3).all():
            return False
    return True


def test_rock_cut_chamber_obstruction_damage():
    """Placing an unexcavated sandstone boulder inside the central chamber must fail clearance."""
    parts = list(builder('petra_khazneh')())
    assert _chamber_void_clear(parts)
    from core.architecture.neon_stone_monuments import block
    damaged = parts + [('cliff_a', block(-1.0, 1.0, 4.0, 8.0, 10.0, 12.0))]
    assert not _chamber_void_clear(damaged)


def test_petra_khazneh_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    urn_found = False
    for role, mesh in builder('petra_khazneh')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        y0, y1 = float(mesh.vertices[:, 1].min()), float(mesh.vertices[:, 1].max())
        min_y = min(min_y, y0)
        max_y = max(max_y, y1)
        xc = float(mesh.vertices[:, 0].mean())
        zc = float(mesh.vertices[:, 2].mean())
        if abs(xc) < 0.5 and abs(zc - pk.THOLOS_Z) < 0.5 and y1 > 40.0 and y0 > 37.0:
            urn_found = True

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental member count, got {total}'
    assert urn_found, 'carved Nabataean Treasury urn missing at tholos crown'
    assert counts['rose_light'] >= 300
    assert counts['carving'] >= 200
    assert min_y < -1.0 and max_y > 46.0
