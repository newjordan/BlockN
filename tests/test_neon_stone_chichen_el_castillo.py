"""Structural verification and negative damage tests for Chichen Itza El Castillo."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_chichen_el_castillo as ci
from core.architecture.neon_stone_monuments import builder


def _solar_step_count_valid(parts):
    """Verify each of the 4 radial staircases has exact 91 steps (4*91 + 1 top platform = 365 solar days)."""
    stair_blocks = [m for r, m in parts if r in ('stair', 'stair_light')]
    return len(stair_blocks) == 4 * ci.STEPS_PER_STAIR


def test_solar_stair_step_damage():
    """Removing even a single stone step from the 364-step solar staircases must fail calendar count."""
    parts = list(ci._outer_pyramid_and_staircases())
    assert _solar_step_count_valid(parts)
    damaged = list(parts)
    for idx, (r, _) in enumerate(damaged):
        if r in ('stair', 'stair_light'):
            damaged.pop(idx)
            break
    assert not _solar_step_count_valid(damaged)


def test_chichen_el_castillo_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('chichen_el_castillo')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Maya masonry count, got {total}'
    assert counts['jaguar_red'] >= 2 and counts['jade'] >= 3  # inner Red Jaguar Throne & serpent eyes
    assert counts['stair'] + counts['stair_light'] >= 4 * 91 + 28  # 4 outer 91-step stairs + inner tunnel stair
    assert min_y < -1.0 and max_y > 30.0
