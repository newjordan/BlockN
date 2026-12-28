"""Structural & joinery verification tests for Romania Maramures Surdesti 54m Spire Church."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_maramures_surdesti as surdesti
from core.architecture.neon_timber_monuments import STREAMS, builder


def _dovetail_corner_fitted(parts):
    """Verify exact Carpathian half-dovetail cheek interlock & oak trunnel seating."""
    a0, b0, a1, b1, p0, p1 = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Course 0 (a0, b0) bounds & exact shared dovetail lap seat plane y=0.18
    if not (np.allclose(a0.bounds, [[-0.15, 0.0, -0.15], [1.95, 0.36, 0.15]], atol=1e-5)
            and np.allclose(b0.bounds, [[-0.15, 0.0, -0.15], [0.15, 0.36, 1.95]], atol=1e-5)):
        return False

    # Check angled dovetail shoulder vertices on a0 (x=0.15 at y=0.18, x=0.21 at y=0.36)
    a0_sh = a0.vertices[np.isclose(a0.vertices[:, 1], 0.18, atol=1e-5)]
    if not (len(a0_sh) >= 4 and np.allclose([a0_sh[:, 0].min(), a0_sh[:, 0].max()], [-0.15, 0.15], atol=1e-5)):
        return False
    b0_sh = b0.vertices[np.isclose(b0.vertices[:, 1], 0.18, atol=1e-5)]
    if not (len(b0_sh) >= 4 and np.allclose([b0_sh[:, 2].min(), b0_sh[:, 2].max()], [-0.15, 0.15], atol=1e-5)):
        return False

    # 2. Course 1 (a1, b1) sits flush atop Course 0 at y = 0.36 .. 0.72
    if not (np.allclose(a1.bounds, [[-0.15, 0.36, -0.15], [1.95, 0.72, 0.15]], atol=1e-5)
            and np.allclose(b1.bounds, [[-0.15, 0.36, -0.15], [0.15, 0.72, 1.95]], atol=1e-5)):
        return False

    # 3. Twin vertical oak trunnels bridge course 0 -> course 1 seam y=0.36 at exact wall centers
    if not (np.allclose(p0.bounds, [[0.68, 0.16, -0.04], [0.76, 0.56, 0.04]], atol=1e-5)
            and np.allclose(p1.bounds, [[-0.04, 0.16, 0.68], [0.04, 0.56, 0.76]], atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(6))
@pytest.mark.parametrize('axis', np.eye(3))
def test_surdesti_dovetail_negative_damage(piece, axis):
    """Displacing any oak crib log or trunnel dowel must break the Carpathian dovetail fit."""
    parts = [m for _, m in surdesti.carpathian_dovetail_joint()]
    assert _dovetail_corner_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _dovetail_corner_fitted(parts)


def test_surdesti_54m_spire_church_structure():
    assert 'maramures_surdesti' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('maramures_surdesti')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 2800
    assert 53.0 <= max_y <= 55.5  # Historic 54 m Gothic wooden spire height!
    # Oak crib-log walls + double-eaved steep oak-shingle roof + 22 m needle spire + 4 spirelets
    assert counts['shingle'] + counts['shingleDark'] >= 2200
    assert counts['logA'] + counts['logADark'] + counts['logB'] + counts['logBDark'] >= 110
    assert counts['mast'] >= 18
    assert counts['iron'] >= 8
