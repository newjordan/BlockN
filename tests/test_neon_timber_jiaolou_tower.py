"""Structural & joinery verification tests for Forbidden City Corner Watchtower (Jiao Lou)."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_jiaolou_tower as jiaolou
from core.architecture.neon_timber_monuments import STREAMS, builder


def _dougong_fitted(parts):
    """Verify exact interlocking cross-lap seating of the Qing dougong bracket cluster."""
    ludou, nigong, huagong, ang, shuatou, *shengs = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Ludou base at y=0, top seat at y=0.22, inner rebate floor at y=0.12
    if not (np.allclose(ludou.bounds[:, 1], [0.0, 0.22], atol=1e-5)
            and np.allclose(ludou.bounds[:, 0], [-0.28, 0.28], atol=1e-5)
            and np.allclose(ludou.bounds[:, 2], [-0.24, 0.24], atol=1e-5)):
        return False

    # 2. Nigong bottom tenon seats exactly onto ludou rebate floor y=0.12 and spans X in [-0.78, 0.78]
    if not (np.allclose(nigong.bounds[:, 1], [0.12, 0.38], atol=1e-5)
            and np.allclose(nigong.bounds[:, 0], [-0.78, 0.78], atol=1e-5)
            and np.allclose(nigong.bounds[:, 2], [-0.11, 0.11], atol=1e-5)):
        return False

    # 3. Huagong bottom seats exactly in nigong top cross-lap notch y=0.28, centered in X=[-0.11, 0.11]
    if not (np.allclose(huagong.bounds[:, 1], [0.28, 0.54], atol=1e-5)
            and np.allclose(huagong.bounds[:, 0], [-0.11, 0.11], atol=1e-5)
            and np.allclose(huagong.bounds[:, 2], [-0.62, 0.86], atol=1e-5)):
        return False

    # 4. Shuatou seats directly into huagong upper notch y=0.44 and spans X in [-0.96, 0.96]
    if not (np.allclose(shuatou.bounds[:, 1], [0.44, 0.70], atol=1e-5)
            and np.allclose(shuatou.bounds[:, 0], [-0.96, 0.96], atol=1e-5)
            and np.allclose(shuatou.bounds[:, 2], [-0.11, 0.11], atol=1e-5)):
        return False

    # 5. Ang lever sits cleanly centered at X=[-0.10, 0.10] projecting past huagong to Z=+1.28
    if not (np.allclose(ang.bounds[:, 0], [-0.10, 0.10], atol=1e-5)
            and np.allclose(ang.bounds[:, 1], [0.40, 0.74], atol=1e-5)
            and np.allclose(ang.bounds[:, 2], [-0.74, 1.28], atol=1e-5)):
        return False

    # 6. Five sheng bearing blocks sit flush on nigong tips (y=0.38), shuatou tips (y=0.70), and huagong nose (y=0.54)
    expected_sheng_centers = [
        [-0.64, 0.43, 0.0],
        [0.64, 0.43, 0.0],
        [-0.82, 0.76, 0.0],
        [0.82, 0.76, 0.0],
        [0.0, 0.60, 0.74],
    ]
    if len(shengs) != 5:
        return False
    for sh, exp in zip(shengs, expected_sheng_centers):
        if not np.allclose(sh.centroid, exp, atol=1e-4):
            return False

    return True


@pytest.mark.parametrize('piece', range(10))
@pytest.mark.parametrize('axis', np.eye(3))
def test_jiaolou_dougong_negative_damage(piece, axis):
    """Displacing any block or lever arm in the Qing dougong cluster must break the fit."""
    parts = [m for _, m in jiaolou.dougong_cluster(scale=1.0)]
    assert _dougong_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _dougong_fitted(parts)


def test_jiaolou_18_columns_9_beams_and_structure():
    assert 'jiaolou_tower' in STREAMS
    assert len(jiaolou.column_positions()) == 18

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('jiaolou_tower')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 4500
    assert 26.0 <= max_y <= 29.0
    # 9 primary structural beams (+ 2 stair stringers yielded as 'stringer')
    assert counts['beam'] == 9
    # 18 main columns + 3 tailiang king-posts = 21 column-role solids
    assert counts['column'] == 21
    # Dense triple-tier dougong brackets (28 + 16 + 12 = 56 clusters)
    assert counts['dou'] == 56
    assert counts['gong'] == 56
    assert counts['qiao'] == 56
    assert counts['ang'] == 56
    # Abundant yellow glazed roof tiles & rolls
    assert counts['yellow'] + counts['yellowDeep'] >= 2000
    assert counts['roll'] >= 900
    assert counts['gold'] >= 60
