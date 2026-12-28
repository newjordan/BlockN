"""Structural & joinery verification tests for Nara Horyu-ji Five-Story Cypress Pagoda."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_horyuji_gojunoto as horyu
from core.architecture.neon_timber_monuments import STREAMS, builder


def _kumohijiki_fitted(parts):
    """Verify exact Asuka-period daito, hijiki, cloud-shaped kumohijiki, kumoto, makito & keta fit."""
    col, daito, hijiki, kumo, kumoto, m_l, m_r, keta = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Column head sits flush at y=0, centered on X=0, Z=0
    if not (np.allclose(col.bounds[:, 1], [-0.75, 0.0], atol=1e-5)
            and np.allclose(col.centroid[[0, 2]], [0.0, 0.0], atol=1e-4)):
        return False

    # 2. Daito capital block spans y=[0.0, 0.24], x=[-0.28, 0.28], z=[-0.24, 0.24]
    if not np.allclose(daito.bounds, [[-0.28, 0.0, -0.24], [0.28, 0.24, 0.24]], atol=1e-5):
        return False

    # 3. Transverse hijiki arm locks into daito rebate at y=0.12, spans X=[-0.82, 0.82]
    if not np.allclose(hijiki.bounds, [[-0.82, 0.12, -0.11], [0.82, 0.36, 0.11]], atol=1e-5):
        return False

    # 4. Sculpted cloud-shaped kumohijiki seats into hijiki notch (X=[-0.11, 0.11], Z=[-0.68, 1.18], Y=[0.16, 0.60])
    if not np.allclose(kumo.bounds, [[-0.11, 0.16, -0.68], [0.11, 0.60, 1.18]], atol=1e-5):
        return False

    # 5. Cloud bearing block (kumoto) sits atop kumohijiki nose at y=[0.54, 0.74], z=[0.66, 1.06]
    if not np.allclose(kumoto.bounds, [[-0.16, 0.54, 0.66], [0.16, 0.74, 1.06]], atol=1e-5):
        return False

    # 6. Twin outer makito dishes seated flush on hijiki tips at x = +/- 0.68, y = [0.36, 0.48]
    for dish, sx in ((m_l, -0.68), (m_r, 0.68)):
        if not np.allclose(dish.bounds, [[sx - 0.12, 0.36, -0.12], [sx + 0.12, 0.48, 0.12]], atol=1e-5):
            return False

    # 7. Eave purlin (keta) sits flush atop kumoto at y=[0.74, 1.02], z=[0.72, 1.00]
    if not np.allclose(keta.bounds, [[-1.15, 0.74, 0.72], [1.15, 1.02, 1.00]], atol=1e-5):
        return False

    return True


@pytest.mark.parametrize('piece', range(8))
@pytest.mark.parametrize('axis', np.eye(3))
def test_horyuji_kumohijiki_negative_damage(piece, axis):
    """Displacing any block or cloud-shaped arm in the Asuka bracket must break the fit."""
    parts = [m for _, m in horyu.asuka_kumohijiki_bracket()]
    assert _kumohijiki_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _kumohijiki_fitted(parts)


def test_horyuji_32m_seismic_shinbashira_pagoda_structure():
    assert 'horyuji_gojunoto' in STREAMS
    assert len(horyu.STORIES) == 5
    # Verify steep Asuka-period taper: 5th story wall width is <= 50% of 1st story!
    assert horyu.STORIES[4][2] / horyu.STORIES[0][2] <= 0.50

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('horyuji_gojunoto')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 4500
    assert 32.0 <= max_y <= 34.0  # Historic 32.5 m total height with 9.5 m bronze sorin!
    # Continuous 8-segment central seismic pendulum column (shinbashira)
    assert counts['shinbashira'] == 8
    # Cloud-shaped kumohijiki brackets on every perimeter column across all 5 stories
    assert counts['kumohijiki'] == 4 * (3 + 3 + 3 + 3 + 2)
    # Abundant dark clay kawara tiles & rolls across mokoshi + 5 cascading pagoda roofs
    assert counts['kawara'] + counts['kawaraDark'] >= 2200
    assert counts['roll'] >= 900
    assert counts['gold'] >= 45  # 9 kurin rings + suien + corner wind-bells + Shumisen statues
