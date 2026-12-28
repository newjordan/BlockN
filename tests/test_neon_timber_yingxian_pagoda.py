"""Structural & joinery verification tests for Shanxi Yingxian Sakyamuni Timber Pagoda."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_yingxian_pagoda as pagoda
from core.architecture.neon_timber_monuments import STREAMS, builder


def _mezzanine_node_fitted(parts):
    """Verify exact interlocking seating of the Liao tube-in-tube mezzanine seismic node."""
    col, ring, caofu, dou, gong, brace, pin = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Column capital sits flush beneath ring-beam at y=0
    if not (np.allclose(col.bounds[:, 1], [-1.15, 0.0], atol=1e-5)
            and np.allclose(col.centroid[[0, 2]], [0.0, 0.0], atol=1e-4)):
        return False

    # 2. Ring-beam (lan_e) spans X=[-1.45, 1.45], Y=[0.0, 0.36], Z=[-0.15, 0.15]
    if not np.allclose(ring.bounds, [[-1.45, 0.0, -0.15], [1.45, 0.36, 0.15]], atol=1e-5):
        return False

    # 3. Radial tie-beam (caofu) locks over lan_e notch at y=0.22, spans X=[-0.14, 0.14], Z=[-1.95, 0.95]
    if not np.allclose(caofu.bounds, [[-0.14, 0.12, -1.95], [0.14, 0.46, 0.95]], atol=1e-5):
        return False

    # 4. Liao capital block (ludou) seats flush on top of caofu at y=0.46..0.72
    if not np.allclose(dou.bounds, [[-0.28, 0.46, -0.24], [0.28, 0.72, 0.24]], atol=1e-5):
        return False

    # 5. Cantilevered huagong arm seats in ludou top rebate at y=0.60..0.90, projecting to Z=+1.25
    if not np.allclose(gong.bounds, [[-0.12, 0.60, -0.65], [0.12, 0.90, 1.25]], atol=1e-5):
        return False

    # 6. Diagonal seismic shear brace connects column (-0.28, y=-1.05) up to caofu underside (y=0.12, z=-1.82)
    if not np.allclose(brace.bounds, [[-0.11, -1.05, -1.82], [0.11, 0.12, -0.28]], atol=1e-5):
        return False

    # 7. Vertical hardwood blind dowel pin centered on column axis X=0, Z=0 bridging y=[-0.15, 0.62]
    if not np.allclose(pin.bounds, [[-0.055, -0.15, -0.055], [0.055, 0.62, 0.055]], atol=1e-5):
        return False

    return True


@pytest.mark.parametrize('piece', range(7))
@pytest.mark.parametrize('axis', np.eye(3))
def test_yingxian_mezzanine_node_negative_damage(piece, axis):
    """Displacing any timber member or dowel in the Liao mezzanine node must break the fit."""
    parts = [m for _, m in pagoda.tube_in_tube_mezzanine_node()]
    assert _mezzanine_node_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _mezzanine_node_fitted(parts)


def test_yingxian_67m_pagoda_structure():
    assert 'yingxian_pagoda' in STREAMS
    assert len(pagoda.STORIES) == 5

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('yingxian_pagoda')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 8000
    assert 65.5 <= max_y <= 68.5  # Historic 67.3 m total height!
    # 4 hidden mezzanine floors * 8 faces * 4 diagonal seismic braces = 128 braces!
    assert counts['brace'] == 128
    # 5 stories * (24 outer + 8 inner) + 32 fujie + 4 mezz * 24 posts + 2 lotus pedestal rings = 290!
    assert counts['column'] == 290
    # 8 iron guy-chains + iron spire sections
    assert counts['iron'] >= 13
    # Abundant clay roof tiles & rolls across all 6 sweeping octagonal roofs
    assert counts['wa'] + counts['waDark'] >= 3000
    assert counts['roll'] >= 1500
    assert counts['gold'] >= 60
