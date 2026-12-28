"""Structural verification and negative damage tests for Borobudur Mandala."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_borobudur_mandala as bb
from core.architecture.neon_stone_monuments import builder


def _arupadhatu_stupa_count_exact(parts):
    """Verify the 3 concentric circular terraces hold exactly 32 + 24 + 16 = 72 perforated dagoba stupas."""
    # Each dagoba stupa yields 12 'dagoba' lattice ribs (6 lower + 6 upper)
    ribs = [m for r, m in parts if r == 'dagoba']
    return len(ribs) == (32 + 24 + 16) * 12


def test_dagoba_ring_damage():
    """Removing a perforated dagoba stupa from the circular Arupadhatu terraces must fail the 72-stupa mandala."""
    parts = list(bb._circular_arupadhatu_and_central_stupa())
    assert _arupadhatu_stupa_count_exact(parts)
    damaged = list(parts)
    removed = 0
    for idx in range(len(damaged) - 1, -1, -1):
        if damaged[idx][0] == 'dagoba':
            damaged.pop(idx)
            removed += 1
            if removed == 12:
                break
    assert not _arupadhatu_stupa_count_exact(damaged)


def test_borobudur_mandala_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('borobudur_mandala')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3200, f'expected monumental mandala member count, got {total}'
    assert counts['dagoba'] == 72 * 12
    assert counts['buddha'] >= 72 * 2 + 1  # 72 seated Buddhas in dagobas + central sealed Buddha
    assert min_y < -1.0 and max_y > 38.0
