"""Structural verification and negative damage tests for the Roman Pantheon."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_roman_pantheon as rp
from core.architecture.neon_stone_monuments import builder


def _oculus_open_to_sky(parts):
    """Verify the 9 m central oculus aperture is unobstructed straight up to the sky."""
    # Check that no dome member intersects the central vertical cylinder r < 4.2 m above y = 1.0 m
    for _, m in parts:
        if float(m.vertices[:, 1].max()) <= 1.0:
            continue
        r = np.hypot(m.vertices[:, 0], m.vertices[:, 2])
        if float(r.min()) < rp.OCULUS_R - 0.3:
            return False
    return True


def test_oculus_blockage_damage():
    """Placing a stone plug across the 9 m oculus aperture must fail open-sky verification."""
    parts = list(rp.coffered_dome_and_oculus())
    assert _oculus_open_to_sky(parts)
    from core.architecture.neon_stone_monuments import cylinder_y
    damaged = parts + [('lead', cylinder_y(3.0, 42.0, 43.0, 0.0, 0.0, sections=12))]
    assert not _oculus_open_to_sky(damaged)


def test_roman_pantheon_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('roman_pantheon')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental member count, got {total}'
    # Exactly 5 rings x 28 bays = 140 recessed sunken coffer backing panels
    assert counts['coffer_back'] == rp.COFFER_RINGS * rp.COFFER_BAYS
    assert counts['coffer_rib'] == 4 * rp.COFFER_RINGS * rp.COFFER_BAYS
    assert counts['coffer_step'] == 4 * rp.COFFER_RINGS * rp.COFFER_BAYS
    assert min_y < -1.5 and max_y > 43.0
