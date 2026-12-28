"""Structural verification and negative damage tests for Abu Simbel Great Temple."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_abu_simbel_great as ab
from core.architecture.neon_stone_monuments import builder


def _equinox_solar_corridor_clear(parts):
    """Verify the 45-metre axial equinox sunlight beam from portal (z=0) to sanctuary gods (z=44.5) is unobstructed."""
    lo_beam = np.array([-1.2, 4.3, 0.0])
    hi_beam = np.array([1.2, 7.2, 44.5])
    for _, m in parts:
        mlo, mhi = m.vertices.min(axis=0), m.vertices.max(axis=0)
        if (np.minimum(mhi, hi_beam) - np.maximum(mlo, lo_beam) > 1e-3).all():
            return False
    return True


def test_equinox_solar_alignment_damage():
    """Blocking the axial temple corridor with a sandstone plug must fail the equinox solar-beam check."""
    parts = list(builder('abu_simbel_great')())
    assert _equinox_solar_corridor_clear(parts)
    from core.architecture.neon_stone_monuments import block
    damaged = parts + [('cliff_a', block(-2.0, 2.0, 2.4, 9.0, 18.0, 20.0))]
    assert not _equinox_solar_corridor_clear(damaged)


def test_abu_simbel_great_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('abu_simbel_great')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Abu Simbel rock-cut member count, got {total}'
    assert counts['statue'] + counts['statue_light'] >= 120
    assert counts['gold'] >= 10
    assert min_y < -1.0 and max_y > 41.0
