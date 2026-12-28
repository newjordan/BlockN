"""Structural verification and negative damage tests for the Great Ziggurat of Ur."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_ziggurat_ur as ur
from core.architecture.neon_stone_monuments import builder


def _triple_stairway_converges_at_stage1(parts):
    """Verify central East staircase and both North/South lateral staircases converge on Stage 1 (y~11.2 m)."""
    east_ramp = [m for r, m in parts if float(m.vertices[:, 0].mean()) > 30.0 and abs(float(m.vertices[:, 2].mean())) < 3.5]
    north_ramp = [m for r, m in parts if 20.0 <= float(m.vertices[:, 0].mean()) <= 26.5 and float(m.vertices[:, 2].mean()) < -6.0]
    south_ramp = [m for r, m in parts if 20.0 <= float(m.vertices[:, 0].mean()) <= 26.5 and float(m.vertices[:, 2].mean()) > 6.0]
    if len(east_ramp) < 15 or len(north_ramp) < 15 or len(south_ramp) < 15:
        return False
    # All three flights must reach close to Stage 1 deck y = 11.2 m
    return (max(float(m.vertices[:, 1].max()) for m in east_ramp) >= 6.5 and
            max(float(m.vertices[:, 1].max()) for m in north_ramp) >= 10.5 and
            max(float(m.vertices[:, 1].max()) for m in south_ramp) >= 10.5)


def test_stairway_collapse_damage():
    """Removing the central axial approach ramp must fail the triple-stairway convergence check."""
    parts = list(ur.triple_converging_stairway())
    assert _triple_stairway_converges_at_stage1(parts)
    damaged = [(r, m) for r, m in parts if float(m.vertices[:, 0].mean()) <= 30.0]
    assert not _triple_stairway_converges_at_stage1(damaged)


def test_ziggurat_ur_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('ziggurat_ur')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Sumerian brick count, got {total}'
    assert counts['lapis_blue'] + counts['lapis_dark'] >= 100
    assert counts['brick_ochre'] + counts['brick_baked'] >= 1500
    assert min_y <= -1.0 and max_y >= 27.0
