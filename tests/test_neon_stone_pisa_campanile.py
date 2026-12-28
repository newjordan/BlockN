"""Structural verification and negative damage tests for the Leaning Tower of Pisa."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_pisa_campanile as pisa
from core.architecture.neon_stone_monuments import builder


def _bell_chamber_overhang_authentic(parts):
    """Verify the 8th-story bell chamber overhangs horizontally by ~3.3..4.2 m due to Pisa's 4.0-deg lean."""
    bells = [m for r, m in parts if r == 'bronze']
    if len(bells) < 21:
        return False
    cx = float(np.mean([m.vertices[:, 0].mean() for m in bells]))
    return 3.0 < cx < 4.5


def test_tower_straightening_damage():
    """Removing the authentic 4.0-degree lean (vertical un-tilted tower) must fail Pisa overhang check."""
    tilted = list(builder('pisa_campanile')())
    assert _bell_chamber_overhang_authentic(tilted)
    vertical = list(pisa.vertical_campanile_tower())
    assert not _bell_chamber_overhang_authentic(vertical)


def test_pisa_campanile_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('pisa_campanile')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Campanile marble count, got {total}'
    assert counts['stair'] == 120   # continuous helical stone staircase inside core well
    assert counts['bronze'] == 7 * 3  # 7 hanging bronze cathedral bells
    assert min_y < -2.0 and max_y > 55.0
