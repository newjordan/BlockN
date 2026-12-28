"""Structural verification and negative damage tests for Roman Colosseum."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_colosseum_flavian as col
from core.architecture.neon_stone_monuments import builder


def _hypogeum_below_arena_floor(parts):
    """Verify the subterranean brick Hypogeum corridors sit cleanly below arena level y = 0."""
    walls = [m for r, m in parts if r in ('brick', 'brick_dark')]
    if len(walls) < 40:
        return False
    return max(float(m.vertices[:, 1].max()) for m in walls) <= 0.1


def test_hypogeum_protrusion_damage():
    """Raising a subterranean Hypogeum wall above the arena floor must fail subsurface clearance."""
    parts = list(col.subterranean_hypogeum())
    assert _hypogeum_below_arena_floor(parts)
    damaged = [(r, m.copy()) for r, m in parts]
    for r, m in damaged:
        if r == 'brick' and float(m.vertices[:, 1].min()) < -4.0:
            m.vertices[:, 1] += 3.5
            break
    assert not _hypogeum_below_arena_floor(damaged)


def test_colosseum_flavian_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('colosseum_flavian')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3500, f'expected monumental Colosseum member count, got {total}'
    assert counts['travertine_light'] >= 48 * 3 * 7  # 3 stories x 48 radial voussoir arches
    assert counts['mast'] == 48 * 2  # 96 velarium awning poles
    assert min_y < -5.0 and max_y > 38.0
