"""Structural & joinery verification tests for Mandalay Shwenandaw Golden Teak Monastery."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_shwenandaw_kyaung as shwe
from core.architecture.neon_timber_monuments import STREAMS, builder


def _teak_stilt_joint_fitted(parts):
    """Verify exact orthogonal double-girder mortises, column tenon pocket, duyin & pegs."""
    stilt_parts = parts[:7]
    gx, gz, col, duyin, p0, p1 = parts[7:]
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Slotted teak stilt spans y in [-0.95, 0.84], x,z in [-0.22, 0.22]
    if not (np.isclose(min(m.bounds[0, 1] for m in stilt_parts), -0.95, atol=1e-5)
            and np.isclose(max(m.bounds[1, 1] for m in stilt_parts), 0.84, atol=1e-5)):
        return False

    # 2. Orthogonal floor girders fit cleanly in stilt slots at y=[0.0, 0.28] and y=[0.32, 0.60]
    if not (np.allclose(gx.bounds, [[-1.65, 0.0, -0.09], [1.65, 0.28, 0.09]], atol=1e-5)
            and np.allclose(gz.bounds, [[-0.09, 0.32, -1.65], [0.09, 0.60, 1.65]], atol=1e-5)):
        return False

    # 3. Gilded sanctuary column seats flush on stilt shoulder y=0.60 with bottom tenon pocket up to y=0.84
    if not np.allclose(col.bounds, [[-0.22, 0.60, -0.22], [0.22, 1.85, 0.22]], atol=1e-5):
        return False
    pocket = col.vertices[np.isclose(col.vertices[:, 1], 0.84, atol=1e-5)]
    if not (len(pocket) >= 4 and np.allclose([pocket[:, 0].min(), pocket[:, 0].max()], [-0.10, 0.10], atol=1e-5)):
        return False

    # 4. Carved duyin flame bracket seats flush on column +X face x=0.22
    if not (np.allclose(duyin.bounds[:, 0], [0.22, 1.28], atol=1e-5)
            and np.allclose(duyin.bounds[:, 1], [0.92, 1.78], atol=1e-5)
            and np.allclose(duyin.bounds[:, 2], [-0.07, 0.07], atol=1e-5)):
        return False

    # 5. Twin hardwood locking pegs outside stilt cheeks
    if not (np.allclose(p0.bounds, [[0.26, -0.08, -0.045], [0.36, 0.36, 0.045]], atol=1e-5)
            and np.allclose(p1.bounds, [[-0.045, 0.24, 0.26], [0.045, 0.68, 0.36]], atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(7, 13))
@pytest.mark.parametrize('axis', np.eye(3))
def test_shwenandaw_stilt_joint_negative_damage(piece, axis):
    """Displacing any girder, column, duyin bracket, or locking peg must break the fit."""
    parts = [m for _, m in shwe.burmese_teak_stilt_joint()]
    assert _teak_stilt_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _teak_stilt_joint_fitted(parts)


def test_shwenandaw_7tier_pyatthat_structure():
    assert 'shwenandaw_kyaung' in STREAMS
    assert shwe.PYATTHAT_TIERS == 7

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('shwenandaw_kyaung')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 2500
    assert 27.5 <= max_y <= 30.0  # 7-tier Pyatthat + Hti umbrella spire!
    # 135 monolithic teak stilts + veranda & outer posts
    assert counts['teakStilt'] >= 150
    # Sculpted Burmese flame corner finials & carved roof tiers
    assert counts['roofTeak'] + counts['roofDark'] >= 1500
    assert counts['duyin'] >= 30
    assert counts['gold'] >= 60
