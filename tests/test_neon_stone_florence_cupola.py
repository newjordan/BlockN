"""Structural verification and negative damage tests for Florence Duomo Cupola."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_florence_cupola as fc
from core.architecture.neon_stone_monuments import builder


def _double_shell_cavity_open(parts):
    """Verify Brunelleschi's inner brick shell and outer terracotta shell enclose a distinct radial gap."""
    y_mid = 0.5 * (fc.DRUM_TOP_Y + fc.DOME_TOP_Y)
    inner_z, outer_z = [], []
    for role, m in parts:
        c = m.vertices.mean(axis=0)
        # Inspect canonical +Z octagonal face center in a narrow latitude course band
        if abs(c[1] - y_mid) > 1.8 or abs(c[0]) > 2.5 or c[2] <= 0:
            continue
        if role in ('brick_inner', 'fresco'):
            inner_z.append(float(c[2]))
        elif role in ('terracotta', 'terracotta_warm'):
            outer_z.append(float(c[2]))
    if not inner_z or not outer_z:
        return False
    # Centerline radial separation minus half-thicknesses (> 2.3 m center-to-center = > 1.3 m clear cavity)
    return (np.mean(outer_z) - np.mean(inner_z)) > 2.3


def test_double_shell_collapse_damage():
    """Collapsing the outer shell inward onto the inner shell must fail double-shell cavity check."""
    parts = list(fc.double_shell_octagonal_cupola())
    assert _double_shell_cavity_open(parts)
    damaged = []
    for r, m in parts:
        mc = m.copy()
        if r in ('terracotta', 'terracotta_warm'):
            mc.vertices[:, [0, 2]] *= 0.80
        damaged.append((r, mc))
    assert not _double_shell_cavity_open(damaged)


def test_florence_cupola_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('florence_cupola')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3500, f'expected monumental member count, got {total}'
    assert counts['terracotta'] + counts['terracotta_warm'] >= 800
    assert counts['brick_inner'] + counts['fresco'] >= 700
    assert counts['pietra_serena'] >= 500  # inter-shell structural ribs + arches
    assert min_y < -1.0 and max_y > 103.0
