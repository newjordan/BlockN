"""Structural & joinery verification tests for Finland Kerimaki World's Largest Wooden Church."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_kerimaki_cathedral as keri
from core.architecture.neon_timber_monuments import STREAMS, builder


def _oculus_joint_fitted(parts):
    """Verify exact seating of pine compression oculus ring, opposing dome ribs, lantern posts & pegs."""
    oc_l, oc_r, oc_f, oc_b, rib_l, rib_r, lp_l, lp_r, tie, p0, p1, p2, p3 = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Compression oculus ring spans y=[0.0, 0.44], x=[-1.15, 1.15], z=[-0.95, 0.95]
    if not (np.allclose(oc_l.bounds, [[-1.15, 0.0, -0.40], [-0.75, 0.44, 0.40]], atol=1e-5)
            and np.allclose(oc_r.bounds, [[0.75, 0.0, -0.40], [1.15, 0.44, 0.40]], atol=1e-5)
            and np.allclose(oc_f.bounds, [[-0.95, 0.0, -0.95], [0.95, 0.44, -0.55]], atol=1e-5)
            and np.allclose(oc_b.bounds, [[-0.95, 0.0, 0.55], [0.95, 0.44, 0.95]], atol=1e-5)):
        return False

    # 2. Twin curved laminated pine dome ribs lock squarely into the oculus mortises at |x|=1.01, y=[0.08, 0.36]
    if not (np.allclose(rib_l.bounds, [[-2.68, -1.36, -0.12], [-1.01, 0.36, 0.12]], atol=1e-5)
            and np.allclose(rib_r.bounds, [[1.01, -1.36, -0.12], [2.68, 0.36, 0.12]], atol=1e-5)):
        return False

    # 3. Twin lantern cupola posts seat flush atop oculus ring at y=[0.44, 1.55], x = +/- 0.92
    if not (np.allclose(lp_l.bounds, [[-1.04, 0.44, -0.12], [-0.80, 1.55, 0.12]], atol=1e-5)
            and np.allclose(lp_r.bounds, [[0.80, 0.44, -0.12], [1.04, 1.55, 0.12]], atol=1e-5)):
        return False

    # 4. Horizontal collar tie-beam seats flush beneath oculus ring at y=[-0.34, 0.0]
    if not np.allclose(tie.bounds, [[-1.25, -0.34, -0.14], [1.25, 0.0, 0.14]], atol=1e-5):
        return False

    # 5. Four oak draw-bore pegs centered at exact rib-mortise & ring-tie locking coordinates
    for peg, exp in zip((p0, p1, p2, p3), ([-1.08, 0.22, 0.0], [1.08, 0.22, 0.0], [-0.92, -0.17, 0.0], [0.92, -0.17, 0.0])):
        if not np.allclose(peg.centroid, exp, atol=1e-4):
            return False

    return True


@pytest.mark.parametrize('piece', range(13))
@pytest.mark.parametrize('axis', np.eye(3))
def test_kerimaki_oculus_negative_damage(piece, axis):
    """Displacing any oculus chord, dome rib, lantern post, tie, or oak peg must break the fit."""
    parts = [m for _, m in keri.nordic_dome_oculus_joint()]
    assert _oculus_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _oculus_joint_fitted(parts)


def test_kerimaki_largest_wooden_cathedral_structure():
    assert 'kerimaki_cathedral' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('kerimaki_cathedral')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 2500
    assert 36.5 <= max_y <= 39.5  # Historic 37 m wooden dome & Nordic cross height!
    # 16 curved laminated pine radial dome ribs * 12 voussoir segments = 192 rib solids!
    assert counts['domeRib'] == 16 * 12
    # 8 crossing columns + 16 arm gallery columns + 12 attic king-posts = 36
    assert counts['column'] == 36
    # Slate-grey cross-roofs & 14.8 m octagonal dome shell
    assert counts['slate'] + counts['slateDark'] >= 1900
    assert counts['pew'] >= 50
