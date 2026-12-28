"""Structural & joinery verification tests for South India Padmanabhapuram Royal Palace."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_padmanabhapuram_palace as padma
from core.architecture.neon_timber_monuments import STREAMS, builder


def _charupadi_joint_fitted(parts):
    """Verify exact seating of rosewood post, bench, sloped charupadi louvers, uttiram & 45-deg rafter."""
    post, bench, ch, s0, s1, s2, s3, uttiram, rafter = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Rosewood veranda post envelope & top tenon up to y=2.25
    if not np.allclose(post.bounds, [[-0.15, 0.0, -0.15], [0.15, 2.25, 0.15]], atol=1e-5):
        return False

    # 2. Built-in teak veranda bench at y=[0.42, 0.56], z=[-0.28, 0.52]
    if not np.allclose(bench.bounds, [[-1.15, 0.42, -0.28], [1.15, 0.56, 0.52]], atol=1e-5):
        return False

    # 3. Sloped Kerala charupadi backrest rib rises from z=0.36..0.52 at y=0.56 outward to z=1.02 at y=1.62
    if not np.allclose(ch.bounds, [[-0.08, 0.56, 0.36], [0.08, 1.62, 1.02]], atol=1e-5):
        return False

    # 4. Four horizontal slatted monsoon breeze louvers seated along the charupadi slope
    for k, slat in enumerate((s0, s1, s2, s3)):
        t = (k + 0.5) / 4.0
        zc = 0.44 + 0.50 * t
        yc = 0.56 + 1.06 * t
        if not np.allclose(slat.bounds, [[-1.15, yc - 0.055, zc - 0.05], [1.15, yc + 0.055, zc + 0.05]], atol=1e-5):
            return False

    # 5. Uttiram wall-plate seats flush on post shoulder y=2.05 with tenon pocket up to y=2.25
    if not np.allclose(uttiram.bounds, [[-1.25, 2.05, -0.15], [1.25, 2.38, 0.15]], atol=1e-5):
        return False

    # 6. 45-deg steeply pitched teak rafter birdsmouth-notched over uttiram (X=[-0.08, 0.08], Z=[-0.85, 1.60])
    if not np.allclose(rafter.bounds, [[-0.08, 1.18, -0.85], [0.08, 3.23, 1.60]], atol=1e-5):
        return False

    return True


@pytest.mark.parametrize('piece', range(9))
@pytest.mark.parametrize('axis', np.eye(3))
def test_padmanabhapuram_charupadi_negative_damage(piece, axis):
    """Displacing any post, bench, charupadi rib, louver, uttiram, or rafter breaks the fit."""
    parts = [m for _, m in padma.kerala_charupadi_joint()]
    assert _charupadi_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _charupadi_joint_fitted(parts)


def test_padmanabhapuram_nalukettu_palace_structure():
    assert 'padmanabhapuram_palace' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('padmanabhapuram_palace')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 2500
    assert 17.5 <= max_y <= 19.5  # 4-story Uppirika Malika tower copper finial!
    # Rich carved black-rosewood colonnades + sloped charupadi veranda louvers
    assert counts['rosewood'] >= 130
    assert counts['louver'] >= 40
    # Terracotta Mangalore-tile monsoon roofs across Nalukettu & Uppirika Malika
    assert counts['tile'] + counts['tileDark'] >= 1900
    assert counts['gold'] >= 10
    assert counts['water'] == 1   # Sunken Nadumuttam open rain-courtyard pool!
