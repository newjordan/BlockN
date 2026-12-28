"""Structural & joinery verification tests for Nara Todai-ji Nandaimon Great South Gate."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_todaiji_nandaimon as gate
from core.architecture.neon_timber_monuments import STREAMS, builder


def _daibutsuyo_joint_fitted(parts):
    """Verify exact through-mortise seating of the 3 sashihijiki arms, makito dishes, nuki & wedges."""
    # First 13 parts are column drum & mortise cheek segments; remaining 12 are arms, makito, nuki, kusabi
    col_parts = parts[:13]
    s1, m1a, m1b, s2, m2a, m2b, s3, m3a, m3b, nuki, k_lo, k_hi = parts[13:]
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Column shaft overall height [-0.85, 2.50] & radius 0.46
    col_lo = min(m.bounds[0, 1] for m in col_parts)
    col_hi = max(m.bounds[1, 1] for m in col_parts)
    if not (np.isclose(col_lo, -0.85, atol=1e-5) and np.isclose(col_hi, 2.50, atol=1e-5)):
        return False

    # 2. Three stepped sashihijiki arms pierce X=[-0.11, 0.11] at exact mortise heights & lengths
    specs = (
        (s1, m1a, m1b, 0.40, 1.15),
        (s2, m2a, m2b, 1.10, 1.85),
        (s3, m3a, m3b, 1.80, 2.55),
    )
    for arm, ma, mb, y0, half_z in specs:
        if not (np.allclose(arm.bounds[:, 0], [-0.11, 0.11], atol=1e-5)
                and np.allclose(arm.bounds[:, 1], [y0, y0 + 0.32], atol=1e-5)
                and np.allclose(arm.bounds[:, 2], [-half_z, half_z], atol=1e-5)):
            return False
        # Twin makito dishes seated flush on top of arm tips at y = y0 + 0.32 .. y0 + 0.50
        for dish, sz in ((ma, -1), (mb, 1)):
            zc = sz * (half_z - 0.18)
            if not np.allclose(dish.centroid, [0.0, y0 + 0.41, zc], atol=1e-4):
                return False

    # 3. Transverse through-tie nuki passes cleanly through lower mortise y=[-0.32, -0.04], Z=[-0.12, 0.12]
    if not np.allclose(nuki.bounds, [[-1.75, -0.32, -0.12], [1.75, -0.04, 0.12]], atol=1e-5):
        return False

    # 4. Twin opposed tapered kusabi locking wedges seat directly atop nuki in y=[-0.04, +0.04]
    if not (np.allclose(k_lo.bounds[:, 0], [-0.52, 0.52], atol=1e-5)
            and np.allclose(k_hi.bounds[:, 0], [-0.52, 0.52], atol=1e-5)
            and np.allclose(k_lo.bounds[:, 2], [-0.11, 0.11], atol=1e-5)
            and np.allclose(k_hi.bounds[:, 2], [-0.11, 0.11], atol=1e-5)
            and np.isclose(k_lo.bounds[0, 1], -0.04, atol=1e-5)
            and np.isclose(k_hi.bounds[1, 1], 0.04, atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(13, 25))
@pytest.mark.parametrize('axis', np.eye(3))
def test_nandaimon_daibutsuyo_negative_damage(piece, axis):
    """Displacing any sashihijiki arm, makito dish, nuki tie, or kusabi wedge must break the fit."""
    parts = [m for _, m in gate.daibutsuyo_pierced_joint()]
    assert _daibutsuyo_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _daibutsuyo_joint_fitted(parts)


def test_nandaimon_18_columns_and_structure():
    assert 'todaiji_nandaimon' in STREAMS
    assert len(gate.COL_XS) * len(gate.COL_ZS) == 18

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('todaiji_nandaimon')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 4800
    assert 26.0 <= max_y <= 28.5
    # 18 monumental unbroken columns + 18 upper truss struts = 36 hashira solids
    assert counts['hashira'] == 36
    # Dense 6-tier pierced Daibutsuyo sashihijiki brackets & makito dishes
    assert counts['sashi1'] + counts['sashi2'] + counts['sashi3'] >= 190
    assert counts['makito'] >= 190
    # Twin colossal Nio guardian statues (6 anatomical solids each = 12)
    assert counts['nio'] == 12
    # Abundant dark kawara roof tiles & rolls + twin gilded shibi finials
    assert counts['kawara'] + counts['kawaraDark'] >= 2000
    assert counts['roll'] >= 1000
    assert counts['gold'] >= 4
