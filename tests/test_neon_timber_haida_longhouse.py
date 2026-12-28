"""Structural & joinery verification tests for Pacific Northwest Haida Red-Cedar Longhouse."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_haida_longhouse as haida
from core.architecture.neon_timber_monuments import STREAMS, builder


def _cradle_joint_fitted(parts):
    """Verify exact U-saddle cradle seating, colossal beam alignment, grooved plate & slotted planks."""
    post, beam, plate, p0, p1, p2, p3, k0, k1 = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Carved house-post envelope & U-saddle floor at y=1.10
    if not np.allclose(post.bounds, [[-0.52, -0.85, -0.36], [0.52, 1.50, 0.36]], atol=1e-5):
        return False

    # 2. Colossal octagonal red-cedar beam sits flush inside the U-cradle (bottom y=1.10, X=[-0.40, 0.40])
    if not (np.allclose(beam.bounds[:, 2], [-1.80, 1.80], atol=1e-5)
            and np.allclose(beam.centroid, [0.0, 1.50, 0.0], atol=1e-4)
            and np.isclose(beam.bounds[0, 1], 1.50 - 0.40 * np.cos(np.pi / 8.0), atol=1e-4)):
        return False

    # 3. Grooved horizontal cedar wall-plate sits at z in [-0.80, -0.44], y in [0.20, 0.54]
    if not np.allclose(plate.bounds, [[-1.60, 0.20, -0.80], [1.60, 0.54, -0.44]], atol=1e-5):
        return False

    # 4. Four vertical split-cedar planks tenon upward into plate dado groove (y=-0.85..0.34, z=[-0.68, -0.56])
    for plank, px in zip((p0, p1, p2, p3), (-1.26, -0.42, 0.42, 1.26)):
        if not np.allclose(plank.bounds, [[px - 0.38, -0.85, -0.68], [px + 0.38, 0.34, -0.56]], atol=1e-5):
            return False

    # 5. Twin cedar tie-keys lock plate to house-post cheeks at x = +/- 0.46
    for key, sx in zip((k0, k1), (-0.46, 0.46)):
        if not np.allclose(key.bounds, [[sx - 0.06, 0.30, -0.64], [sx + 0.06, 0.46, -0.20]], atol=1e-5):
            return False

    return True


@pytest.mark.parametrize('piece', range(9))
@pytest.mark.parametrize('axis', np.eye(3))
def test_haida_beam_cradle_negative_damage(piece, axis):
    """Displacing the house-post, colossal beam, grooved plate, any wall plank, or key breaks the fit."""
    parts = [m for _, m in haida.haida_beam_cradle_joint()]
    assert _cradle_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _cradle_joint_fitted(parts)


def test_haida_longhouse_and_totem_structure():
    assert 'haida_longhouse' in STREAMS

    counts = Counter()
    max_y = -np.inf
    min_y = np.inf
    total = 0
    for role, mesh in builder('haida_longhouse')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))
        min_y = min(min_y, float(mesh.bounds[0, 1]))

    assert total >= 3000
    assert 15.0 <= max_y <= 16.5   # 15.6 m frontal portal totem pole with Three Watchmen!
    assert min_y <= -1.4           # Excavated sunken dax'a house-pit!
    # 6 colossal unbroken 19.6 m longitudinal cedar beams
    assert counts['ridgeBeam'] == 6
    # 12 interior carved house-posts + 4 smoke-hatch posts = 16
    assert counts['housePost'] == 16
    # Split-cedar overlapping roof planks
    assert counts['roofPlank'] + counts['roofDark'] >= 2800
    # Formline polychromy (black, red, teal) & cedar canoe
    assert counts['formBlack'] >= 8 and counts['formRed'] >= 20 and counts['formTeal'] >= 10
    assert counts['canoe'] >= 10
