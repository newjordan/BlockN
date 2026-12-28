"""Structural verification and negative damage tests for Hagia Sophia."""
from collections import Counter
from math import sqrt

import numpy as np
import pytest

from core.architecture import neon_stone_hagia_sophia as hs
from core.architecture.neon_stone_monuments import builder


def _pendentive_on_sphere(parts, tol=0.22):
    """Verify curved pendentive masonry courses lie on the circumscribing sphere R_s = R*sqrt(2)."""
    r_sphere = hs.DOME_R * sqrt(2.0)
    center = np.array([0.0, hs.SPRING_Y, 0.0])
    # Skip index 0 (the solid pier-corner anchor block)
    curved = [m for _, m in parts[1:] if m.vertices[:, 1].max() <= hs.CROWN_Y + 1.45]
    if len(curved) < 60:
        return False
    for m in curved:
        d = np.linalg.norm(m.vertices - center, axis=1)
        # Inner vertices lie on R_s; outer vertices lie on R_s + thickness (~1.35)
        if abs(d.min() - r_sphere) > tol or d.max() > r_sphere + 1.65:
            return False
    return True


@pytest.mark.parametrize('axis', np.eye(3))
def test_pendentive_spherical_damage(axis):
    """Displacing a pendentive course off the circumscribing sphere must fail verification."""
    parts = list(hs.pendentive_quadrant())
    # Exclude exterior square haunch blocks (role == 'ashlar'/'lead')
    curved = [(r, m) for r, m in parts if r.startswith('pendentive')]
    assert _pendentive_on_sphere(curved)
    damaged = [(r, m.copy()) for r, m in curved]
    damaged[len(damaged) // 2][1].apply_translation(0.55 * axis)
    assert not _pendentive_on_sphere(damaged)


def test_hagia_sophia_monument_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    drum_piers = 0
    for role, mesh in builder('hagia_sophia')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))
        if role == 'drum' and mesh.vertices[:, 1].min() > hs.CROWN_Y and mesh.vertices[:, 1].max() < hs.DRUM_TOP_Y - 0.2:
            drum_piers += 1

    total = sum(counts.values())
    assert total >= 3500, f'expected monumental member count, got {total}'
    assert drum_piers == hs.N_DOME_WINDOWS  # 40 pierced dome drum window piers
    assert counts['pendentive'] + counts['pendentive_gold'] >= 4 * 100
    assert counts['rib'] >= 400
    assert counts['minaret'] >= 4 * 14
    assert min_y < -2.0 and max_y > 74.0  # plinth to minaret finials
