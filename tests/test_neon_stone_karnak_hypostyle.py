"""Structural verification and negative damage tests for Karnak Great Hypostyle Hall."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_karnak_hypostyle as kk
from core.architecture.neon_stone_monuments import builder


def _clerestory_elevates_above_side_roof(parts):
    """Verify the central nave columns & clerestory grille windows rise cleanly above the lower wing roofs."""
    grilles = [m for r, m in parts if r == 'clerestory_grille']
    if len(grilles) < 60:
        return False
    y_lo = min(float(m.vertices[:, 1].min()) for m in grilles)
    y_hi = max(float(m.vertices[:, 1].max()) for m in grilles)
    return y_lo > kk.SIDE_COL_H + 1.0 and y_hi < kk.NAVE_COL_H


def test_clerestory_collapse_damage():
    """Lowering the stone clerestory grilles down below the wing roof line must fail daylight clerestory elevation."""
    parts = list(kk._hypostyle_forest_and_clerestory())
    assert _clerestory_elevates_above_side_roof(parts)
    damaged = []
    for r, m in parts:
        mc = m.copy()
        if r == 'clerestory_grille':
            mc.vertices[:, 1] -= 5.0
        damaged.append((r, mc))
    assert not _clerestory_elevates_above_side_roof(damaged)


def test_karnak_hypostyle_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('karnak_hypostyle')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 2800, f'expected monumental Karnak column-forest count, got {total}'
    assert counts['clerestory_grille'] == 2 * 6 * 6  # 72 stone clerestory grille louvers
    assert counts['papyrus_capital'] >= kk.N_NAVE_COLS * 2 + kk.N_SIDE_COLS
    assert min_y < -1.0 and max_y > 27.0
