"""Structural & joinery verification tests for Guizhou Dong 13-Tier Cedar Drum Tower."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_dong_drumtower as dong
from core.architecture.neon_timber_monuments import STREAMS, builder


def _chuandou_hub_fitted(parts):
    """Verify exact orthogonal Chuandou through-mortises, guazhu seat, sloping rafter & pins."""
    mast_parts = parts[:7]
    cx, cz, guazhu, rafter, pin_x, pin_z = parts[7:]
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Slotted core cedar mast envelope spans x,z in [-0.21, 0.21], y in [-0.70, 1.65]
    if not (np.isclose(min(m.bounds[0, 1] for m in mast_parts), -0.70, atol=1e-5)
            and np.isclose(max(m.bounds[1, 1] for m in mast_parts), 1.65, atol=1e-5)):
        return False

    # 2. Pierced X tie-beam (chuanX) fits lower mortise y=[0.0, 0.28], Z=[-0.08, 0.08]
    if not np.allclose(cx.bounds, [[-1.25, 0.0, -0.08], [2.05, 0.28, 0.08]], atol=1e-5):
        return False

    # 3. Orthogonal pierced Z tie-beam (chuanZ) fits upper mortise y=[0.42, 0.70], X=[-0.08, 0.08]
    if not np.allclose(cz.bounds, [[-0.08, 0.42, -1.65], [0.08, 0.70, 1.65]], atol=1e-5):
        return False

    # 4. Vertical Chuandou strut (guazhu) seats cleanly inside chuanX pocket x=[1.15, 1.45], y=[0.20, 1.05]
    if not np.allclose(guazhu.bounds, [[1.15, 0.20, -0.09], [1.45, 1.05, 0.09]], atol=1e-5):
        return False
    notch = cx.vertices[np.isclose(cx.vertices[:, 1], 0.20, atol=1e-5)]
    if not (len(notch) >= 4 and np.allclose([notch[:, 0].min(), notch[:, 0].max()], [1.15, 1.45], atol=1e-5)):
        return False

    # 5. Sloping cantilevered rafter spans x=[0.21, 2.25], Z=[-0.08, 0.08] with top at y=1.62
    if not (np.allclose(rafter.bounds[:, 0], [0.21, 2.25], atol=1e-5)
            and np.allclose(rafter.bounds[:, 2], [-0.08, 0.08], atol=1e-5)
            and np.isclose(rafter.bounds[1, 1], 1.62, atol=1e-5)):
        return False

    # 6. Twin hardwood locking pins sit cleanly outside the mast cheeks
    if not (np.allclose(pin_x.bounds, [[0.25, -0.08, -0.045], [0.35, 0.36, 0.045]], atol=1e-5)
            and np.allclose(pin_z.bounds, [[-0.045, 0.34, 0.25], [0.045, 0.78, 0.35]], atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(7, 13))
@pytest.mark.parametrize('axis', np.eye(3))
def test_dong_chuandou_hub_negative_damage(piece, axis):
    """Displacing any pierced tie-beam, guazhu strut, rafter, or locking pin must break the fit."""
    parts = [m for _, m in dong.chuandou_pierced_hub()]
    assert _chuandou_hub_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _chuandou_hub_fitted(parts)


def test_dong_13_tier_drumtower_structure():
    assert 'dong_drumtower' in STREAMS
    assert dong.NUM_TIERS == 13

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('dong_drumtower')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 4500
    assert 29.0 <= max_y <= 32.0  # ~30 m soaring fir-tree drum tower!
    # Exact 4 colossal unbroken core cedar masts (leigongzhu)
    assert counts['coreMast'] == 4
    # 13 tiers * 2 orthogonal pairs of pierced Chuandou ties = 26 each
    assert counts['chuanX'] == 26
    assert counts['chuanZ'] == 26
    # Abundant octagonal dark-tile roof eaves across all 13 tiers
    assert counts['tile'] + counts['tileDark'] >= 3500
    assert counts['drum'] == 1
    assert counts['ember'] == 1
