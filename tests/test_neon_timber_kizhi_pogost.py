"""Structural & joinery verification tests for Kizhi Transfiguration 22-Dome Log Cathedral."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_kizhi_pogost as kizhi
from core.architecture.neon_timber_monuments import STREAMS, builder


def _corner_saddle_fitted(parts, apothem=7.6, base_y=0.0):
    """Verify the 3-course octagonal saddle-notch joint & oak nagel dowels mate exactly."""
    m0, m1, m2, m3, d0, d1 = parts
    # 1. All meshes must be watertight positive-volume solids
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 2. Course 0: face 0 (m0, lower) and face 1 (m1, upper) share the exact mid-course horizontal plane
    mid0 = base_y + 0.5 * kizhi.COURSE
    if not (np.isclose(m0.bounds[0, 1], base_y, atol=1e-6)
            and np.isclose(m0.bounds[1, 1], base_y + kizhi.COURSE, atol=1e-6)
            and np.isclose(m1.bounds[0, 1], base_y, atol=1e-6)
            and np.isclose(m1.bounds[1, 1], base_y + kizhi.COURSE, atol=1e-6)):
        return False

    # 3. Check exact saddle contact at the corner (x = apothem*T, z = apothem)
    cx = apothem * kizhi.T
    # Face-0 log m0 must have saddle seat vertices at y = mid0 around the corner
    notch_y0 = m0.vertices[
        (np.abs(m0.vertices[:, 0] - cx) < 0.45) & np.isclose(m0.vertices[:, 1], mid0, atol=1e-5)
    ]
    if len(notch_y0) < 4:
        return False

    # Face-1 log m1 (rotated by pi/4) must have matching saddle cheek vertices at y = mid0 in the exact same corner zone
    notch_y1 = m1.vertices[
        (np.abs(m1.vertices[:, 0] - cx) < 0.55)
        & (np.abs(m1.vertices[:, 2] - apothem) < 0.55)
        & np.isclose(m1.vertices[:, 1], mid0, atol=1e-5)
    ]
    if len(notch_y1) < 4:
        return False

    # Exact vertex coincidence along the 45-deg saddle seat seam between m0 and m1
    dists = np.linalg.norm(notch_y0[:, None, :] - notch_y1[None, :, :], axis=2)
    if (dists.min(axis=1) < 1e-4).sum() < 2:
        return False

    # 4. Course 1 (m2, m3) sits flush on course 0 (m0, m1) at y = base_y + COURSE
    top0 = base_y + kizhi.COURSE
    if not (np.isclose(m2.bounds[0, 1], top0, atol=1e-6)
            and np.isclose(m3.bounds[0, 1], top0, atol=1e-6)):
        return False

    # Check vertical stack alignment between m0 and m2, and between m1 and m3
    if not (np.allclose(m0.bounds[:, [0, 2]], m2.bounds[:, [0, 2]], atol=1e-5)
            and np.allclose(m1.bounds[:, [0, 2]], m3.bounds[:, [0, 2]], atol=1e-5)):
        return False

    # 5. Oak nagel dowels must seat at their exact blind-mortise coordinates bridging y = top0
    c0_expected = np.array([cx - 0.68, top0, apothem])
    c1_local = np.array([-(cx - 0.68), top0, apothem])
    ang = np.pi / 4
    c1_expected = c1_local @ np.array([[np.cos(ang), 0.0, -np.sin(ang)], [0.0, 1.0, 0.0], [np.sin(ang), 0.0, np.cos(ang)]])
    if not (np.allclose(d0.centroid, c0_expected, atol=1e-4)
            and np.allclose(d1.centroid, c1_expected, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize('piece', range(6))
@pytest.mark.parametrize('axis', np.eye(3))
def test_kizhi_saddle_notch_negative_damage(piece, axis):
    """Displacing any log or dowel in the octagonal saddle-notch joint must break the fit."""
    parts = [m for _, m in kizhi.joinery_corner_assembly(apothem=7.6, base_y=0.0)]
    assert _corner_saddle_fitted(parts)
    parts[piece].apply_translation(0.08 * axis)
    assert not _corner_saddle_fitted(parts)


def test_kizhi_22_domes_and_structure():
    assert 'kizhi_pogost' in STREAMS
    domes = kizhi.dome_centers()
    assert len(domes) == 22

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('kizhi_pogost')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 5000
    assert 35.0 <= max_y <= 40.0  # Historic ~37m height
    # 22 domes -> 22 crosses * 4 pieces (1 shaft + 3 bars) = 88 spire pieces
    assert counts['spire'] == 22 * 4
    # Must contain interlocking saddle logs, bochka shakes, iconostasis & nebo elements
    assert counts['silllog'] + counts['silllogDark'] > 400
    assert counts['caplog'] + counts['caplogDark'] > 400
    assert counts['silver'] + counts['aspen'] + counts['pearl'] > 4000
    assert counts['nagel'] >= 32
    assert counts['gold'] > 40
