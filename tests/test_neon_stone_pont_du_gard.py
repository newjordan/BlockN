"""Structural verification and negative damage tests for Pont du Gard."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_pont_du_gard as pdg
from core.architecture.neon_stone_monuments import builder


def _specus_channel_continuous(parts):
    """Verify the water specus channel runs continuously from end to end above Tier 3."""
    water = [m for r, m in parts if r == 'water' and m.vertices[:, 1].min() > pdg.TIER3_TOP_Y]
    if len(water) < 50:
        return False
    water.sort(key=lambda m: float(m.vertices[:, 0].min()))
    for a, b in zip(water, water[1:]):
        if float(b.vertices[:, 0].min()) - float(a.vertices[:, 0].max()) > 0.15:
            return False
    span = float(water[-1].vertices[:, 0].max() - water[0].vertices[:, 0].min())
    return span > 240.0


def test_specus_breach_damage():
    """Removing a water specus channel segment must fail continuous hydraulic channel check."""
    bays, x_end = pdg._bay_layout()
    parts = list(pdg._tier3_upper_arcade_and_specus(bays, x_end))
    assert _specus_channel_continuous(parts)
    # Remove one middle water channel segment to simulate hydraulic breach
    damaged = []
    removed = False
    for r, m in parts:
        if (not removed) and r == 'water' and abs(float(m.vertices[:, 0].mean())) < 5.0:
            removed = True
            continue
        damaged.append((r, m))
    assert removed
    assert not _specus_channel_continuous(damaged)


def test_pont_du_gard_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    t1_voussoirs = 0
    t2_voussoirs = 0
    t3_voussoirs = 0
    for role, mesh in builder('pont_du_gard')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        y0, y1 = float(mesh.vertices[:, 1].min()), float(mesh.vertices[:, 1].max())
        min_y = min(min_y, y0)
        max_y = max(max_y, y1)
        if role == 'voussoir':
            ym = 0.5 * (y0 + y1)
            if ym < pdg.TIER1_TOP_Y:
                t1_voussoirs += 1
            elif ym < pdg.TIER2_TOP_Y:
                t2_voussoirs += 1
            else:
                t3_voussoirs += 1

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental member count, got {total}'
    # 6 lower arches x 3 parallel rings; 11 middle arches x 2 rings; 35 upper arches
    assert t1_voussoirs >= 280
    assert t2_voussoirs >= 300
    assert t3_voussoirs >= 35 * 8
    assert counts['boss'] >= 60
    assert min_y < -1.5 and max_y > 49.0
