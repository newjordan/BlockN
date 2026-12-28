"""Structural & joinery verification tests for Nepal Bhaktapur Nyatapola 5-Tier Pagoda."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_nyatapola_bhaktapur as nya
from core.architecture.neon_timber_monuments import STREAMS, builder


def _tundal_joint_fitted(parts):
    """Verify exact seating of Newari nidal beam, dhalin joist, 45-deg tundal strut, purlin & chuku pins."""
    nidal, dhalin, tundal, purlin, rafter, c0, c1 = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Nidal horizontal seismic wall-band beam spans X=[-1.45, 1.45], Y=[0.0, 0.34], Z=[-0.18, 0.18]
    if not np.allclose(nidal.bounds, [[-1.45, 0.0, -0.18], [1.45, 0.34, 0.18]], atol=1e-5):
        return False

    # 2. Dhalin transverse floor joist locks squarely into nidal top notch y=0.24, X=[-0.12, 0.12]
    if not np.allclose(dhalin.bounds, [[-0.12, 0.24, -1.45], [0.12, 0.54, 0.26]], atol=1e-5):
        return False

    # 3. 45-deg angled tundal strut seats against nidal front face z=0.18 & cradles purlin at z=[1.32, 1.62]
    if not np.allclose(tundal.bounds, [[-0.11, 0.04, 0.18], [0.11, 1.44, 1.62]], atol=1e-5):
        return False

    # 4. Eave purlin (nas) rests flush inside tundal top cradle at y=[1.34, 1.62], z=[1.32, 1.62]
    if not np.allclose(purlin.bounds, [[-1.45, 1.34, 1.32], [1.45, 1.62, 1.62]], atol=1e-5):
        return False

    # 5. Sloping roof rafter spans X=[-0.08, 0.08], Z=[-0.55, 2.05], crest at y=2.75
    if not (np.allclose(rafter.bounds[:, 0], [-0.08, 0.08], atol=1e-5)
            and np.allclose(rafter.bounds[:, 2], [-0.55, 2.05], atol=1e-5)
            and np.isclose(rafter.bounds[1, 1], 2.75, atol=1e-5)):
        return False

    # 6. Twin Newari seismic wooden wedges (chuku) straddle nidal at z = -0.22 and +0.22
    if not (np.allclose(c0.bounds, [[-0.05, 0.14, -0.26], [0.05, 0.64, -0.18]], atol=1e-5)
            and np.allclose(c1.bounds, [[-0.05, 0.14, 0.18], [0.05, 0.64, 0.26]], atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(7))
@pytest.mark.parametrize('axis', np.eye(3))
def test_nyatapola_tundal_joint_negative_damage(piece, axis):
    """Displacing any beam, tundal strut, purlin, rafter, or chuku wedge must break the fit."""
    parts = [m for _, m in nya.newari_tundal_strut_joint()]
    assert _tundal_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _tundal_joint_fitted(parts)


def test_nyatapola_5tier_plinth_and_pagoda_structure():
    assert 'nyatapola_bhaktapur' in STREAMS
    assert len(nya.PLINTH_TIERS) == 5
    assert len(nya.PAGODA_TIERS) == 5

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('nyatapola_bhaktapur')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 3100
    assert 31.5 <= max_y <= 34.0  # ~32 m total Himalayan pagoda height!
    # 5 pairs = 10 guardian statues (each has body + head = 2 guardian solids -> 20 solids!)
    guardian_total = (counts['guardianStone'] + counts['guardianGrey']
                      + counts['guardianOchre'] + counts['guardianGold'])
    assert guardian_total == 20
    # Dense 45-deg angled Newari tundal struts across all 5 pagoda roofs + ground colonnade capitals
    assert counts['tundal'] >= 130
    # Terracotta jhingati roof tiles across all 5 cascading roofs
    assert counts['tile'] + counts['tileDark'] >= 2200
    assert counts['gold'] >= 40
