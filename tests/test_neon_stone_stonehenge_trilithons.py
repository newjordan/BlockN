"""Structural verification and negative damage tests for Stonehenge Megalithic Henge."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_stonehenge_trilithons as sh
from core.architecture.neon_stone_monuments import builder


def _trilithons_grade_upward_to_solstice_axis(parts):
    """Verify the 5 Sarsen Trilithons carry tenon bosses and grade smoothly up to the Great Central Trilithon (>8.5 m)."""
    tenons = [m for r, m in parts if r == 'tenon_stone']
    lintels = [m for r, m in parts if r in ('lintel_light', 'sarsen_warm') and float(m.vertices[:, 1].max()) > 6.5]
    if len(tenons) < 20 or len(lintels) < 15:
        return False
    # Great Central Trilithon at West (-X, x < -5.5) must be strictly taller than Front Pair (x > 0.0)
    west_max = max(float(m.vertices[:, 1].max()) for m in lintels if float(m.vertices[:, 0].mean()) < -5.5)
    front_max = max(float(m.vertices[:, 1].max()) for m in lintels if float(m.vertices[:, 0].mean()) > 0.0)
    return west_max >= front_max + 1.3


def test_great_trilithon_collapse_damage():
    """Removing the capstone lintel of the Great Central Trilithon must fail the graded-height check."""
    parts = list(sh.great_trilithon_horseshoe())
    assert _trilithons_grade_upward_to_solstice_axis(parts)
    collapsed = [(r, m) for r, m in parts if not (float(m.vertices[:, 1].max()) > 8.0 and float(m.vertices[:, 0].mean()) < -5.0)]
    assert not _trilithons_grade_upward_to_solstice_axis(collapsed)


def test_stonehenge_trilithons_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('stonehenge_trilithons')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental megalithic stone count, got {total}'
    assert counts['tenon_stone'] >= 80
    assert counts['bluestone'] + counts['bluestone_dark'] >= 650
    assert counts['altar_sandstone'] >= 2
    assert min_y <= -1.2 and max_y >= 8.7
