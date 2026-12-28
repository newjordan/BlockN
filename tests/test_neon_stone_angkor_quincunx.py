"""Structural verification and negative damage tests for Angkor Wat Quincunx."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_angkor_quincunx as aw
from core.architecture.neon_stone_monuments import builder


def _prasat_monotonically_tapers(parts, cx, cz):
    """Verify redented lotus tiers taper monotonically upward in horizontal footprint."""
    antefixes = [m for r, m in parts if r == 'antefix']
    if len(antefixes) < 12 * 5:
        return False
    # Group antefixes by tier height bands (12 per tier)
    antefixes.sort(key=lambda m: float(m.vertices[:, 1].min()))
    radii = []
    for k in range(0, len(antefixes), 12):
        band = antefixes[k:k + 12]
        if len(band) < 12:
            break
        pts = np.vstack([m.vertices for m in band])
        r_max = float(np.hypot(pts[:, 0] - cx, pts[:, 2] - cz).max())
        radii.append(r_max)
    return len(radii) >= 5 and all(radii[i] > radii[i + 1] + 0.05 for i in range(len(radii) - 1))


def test_prasat_corbel_taper_damage():
    """Flaring or displacing an upper antefix ring outward must fail monotonic lotus taper."""
    parts = list(aw.prasat_tower(0.0, 0.0, aw.CENTRAL_TOWER_BASE_Y, 6.6, 33.5, aw.CENTRAL_TOWER_TIERS, hollow=True))
    assert _prasat_monotonically_tapers(parts, 0.0, 0.0)
    damaged = [(r, m.copy()) for r, m in parts]
    # Push highest antefix outward radially by 6 m
    top_idx = max((i for i, (r, _) in enumerate(damaged) if r == 'antefix'),
                  key=lambda i: float(damaged[i][1].vertices[:, 1].max()))
    damaged[top_idx][1].apply_translation([6.0, 0.0, 6.0])
    assert not _prasat_monotonically_tapers(damaged, 0.0, 0.0)


def test_angkor_quincunx_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('angkor_quincunx')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3500, f'expected monumental member count, got {total}'
    # 5 quincunx towers (9 + 4*7 = 37 tiers) + 4 Tier-2 corner turrets (4*4 = 16 tiers) = 53 tiers * 12 antefixes = 636
    assert counts['antefix'] >= 630
    assert counts['roof_tile'] >= 150
    assert min_y < -1.5 and max_y > 51.0
