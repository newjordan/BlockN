"""Structural verification and negative damage tests for Chartres Gothic Choir."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_chartres_choir as ch
from core.architecture.neon_stone_monuments import builder


def _flyer_bridges_aisle_span(parts):
    """Verify flying buttresses span continuously from the choir clerestory pier out to the outer buttress pier."""
    flyers = [m for r, m in parts if r == 'flyer']
    if len(flyers) < 20:
        return False
    zs = np.concatenate([m.vertices[:, 2] for m in flyers])
    return float(zs.min()) < ch.NAVE_HALF + 1.0 and float(zs.max()) > ch.BUTTRESS_Z - 0.5


def test_flying_buttress_severed_damage():
    """Severing the outer half of a flying buttress must fail continuous aisle-span bridging."""
    parts = list(ch.wheel_spoke_flying_buttress(0.0, side=1))
    assert _flyer_bridges_aisle_span(parts)
    damaged = [(r, m) for r, m in parts if not (r == 'flyer' and float(m.vertices[:, 2].mean()) > 16.0)]
    assert not _flyer_bridges_aisle_span(damaged)


def test_chartres_choir_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('chartres_choir')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3500, f'expected monumental High Gothic member count, got {total}'
    assert counts['flyer'] >= 300
    assert counts['spoke'] >= 450
    assert counts['vault_rib'] >= 300
    assert min_y < -1.0 and max_y > 50.0
