"""Structural verification and negative damage tests for the Dome of the Rock."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_dome_of_the_rock as dor
from core.architecture.neon_stone_monuments import builder


def _has_double_shell_cavity(parts):
    """Verify concentric gilded outer dome & coffered inner dome maintain a real radial cavity (~0.8 m)."""
    outer_r, inner_r = [], []
    for role, m in parts:
        ym = float(m.vertices[:, 1].mean())
        if not (25.0 <= ym <= 30.0):
            continue
        rm = float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).mean())
        if role in ('gold', 'gold_bright'):
            outer_r.append(rm)
        elif role in ('inner_dome_red', 'mosaic_gold'):
            inner_r.append(rm)
    if len(outer_r) < 50 or len(inner_r) < 40:
        return False
    return (np.mean(outer_r) - np.mean(inner_r)) >= 0.70


def test_double_shell_collapse_damage():
    """Collapsing the inner dome shell outward into the outer shell must fail the cavity check."""
    parts = list(dor.drum_and_double_dome())
    assert _has_double_shell_cavity(parts)
    damaged = []
    for role, m in parts:
        mc = m.copy()
        if role in ('inner_dome_red', 'mosaic_gold') and float(mc.vertices[:, 1].mean()) >= 24.0:
            mc.vertices[:, 0] *= 1.13
            mc.vertices[:, 2] *= 1.13
        damaged.append((role, mc))
    assert not _has_double_shell_cavity(damaged)


def test_dome_of_the_rock_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('dome_of_the_rock')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental member count, got {total}'
    assert counts['ablaq_dark'] >= 150
    assert counts['iznik_blue'] >= 100
    assert counts['gold'] + counts['gold_bright'] >= 500
    assert counts['bedrock'] + counts['bedrock_light'] >= 80
    assert min_y <= -3.0 and max_y >= 38.0
