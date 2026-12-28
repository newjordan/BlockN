"""Structural verification and negative damage tests for Lalibela Bete Giyorgis."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_lalibela_giorgis as lg
from core.architecture.neon_stone_monuments import builder


def _sunken_trench_open_around_church(parts):
    """Verify the monolithic church sits free inside an open excavated courtyard pit (|x| or |z| in 8..11.5)."""
    # Check an open circumambulation ring around the Greek-cross church inside the pit (y = 2.0..12.0)
    for _, m in parts:
        y0, y1 = float(m.vertices[:, 1].min()), float(m.vertices[:, 1].max())
        if y1 < 2.0 or y0 > 12.0:
            continue
        c = m.vertices.mean(axis=0)
        # Check the four open corner quadrants of the sunken pit: |x| in (7.0, 11.2) and |z| in (7.0, 11.2)
        if 7.0 < abs(c[0]) < 11.2 and 7.0 < abs(c[2]) < 11.2:
            return False
    return True


def test_sunken_pit_backfill_damage():
    """Backfilling a corner of the excavated courtyard pit must fail trench clearance check."""
    parts = list(builder('lalibela_giorgis')())
    assert _sunken_trench_open_around_church(parts)
    from core.architecture.neon_stone_monuments import block
    damaged = parts + [('rock_a', block(7.5, 10.5, 2.0, 10.0, 7.5, 10.5))]
    assert not _sunken_trench_open_around_church(damaged)


def test_lalibela_giorgis_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('lalibela_giorgis')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental rock-cut member count, got {total}'
    assert counts['roof_cross'] >= 16  # triple nested relief Greek-cross roof
    assert counts['gold'] >= 1
    assert min_y < -1.0 and max_y > 13.4
