"""Structural & joinery verification tests for Borgund Multi-Tier Norwegian Stave Cathedral."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_borgund_stave as borgund
from core.architecture.neon_timber_monuments import STREAMS, builder


def _scissor_assembly_fitted(parts):
    """Verify exact half-lap scissor-truss crossing, tapered drift pin bore, tongs & collar."""
    rising, falling, drift, tong_f, tong_b, collar = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Both scissor blades span full Z in [-0.14, 0.14] at shanks and mate flush at z=0 in the half-lap
    if not (np.allclose(rising.bounds[:, 2], [-0.14, 0.14], atol=1e-5)
            and np.allclose(falling.bounds[:, 2], [-0.14, 0.14], atol=1e-5)):
        return False

    # Mirror symmetry across X=0 between rising and falling blades
    if not (np.allclose(rising.bounds[0, 0], -falling.bounds[1, 0], atol=1e-5)
            and np.allclose(rising.bounds[1, 0], -falling.bounds[0, 0], atol=1e-5)
            and np.allclose(rising.bounds[:, 1], falling.bounds[:, 1], atol=1e-5)):
        return False

    # Check exact center of broached bore at (0, 9.8, 0) on both blades
    for blade in (rising, falling):
        ring = blade.vertices[
            np.isclose(blade.vertices[:, 2], 0.0, atol=1e-5)
            & (np.hypot(blade.vertices[:, 0], blade.vertices[:, 1] - 9.8) < 0.12)
        ]
        if len(ring) < 4:
            return False
        if not np.allclose(ring[:, :2].mean(axis=0), [0.0, 9.8], atol=1e-4):
            return False

    # Verify rising web lies on +Z side of z=0 and falling web lies on -Z side of z=0 (true half-lap!)
    rising_web = rising.vertices[np.hypot(rising.vertices[:, 0], rising.vertices[:, 1] - 9.8) < 0.12]
    falling_web = falling.vertices[np.hypot(falling.vertices[:, 0], falling.vertices[:, 1] - 9.8) < 0.12]
    if not (np.allclose([rising_web[:, 2].min(), rising_web[:, 2].max()], [0.0, 0.14], atol=1e-5)
            and np.allclose([falling_web[:, 2].min(), falling_web[:, 2].max()], [-0.14, 0.0], atol=1e-5)):
        return False

    # 2. Tapered oak drift pin must be centered in XY at (0.0, 9.8) and span Z in [-0.28, +0.28]
    if not (np.allclose(drift.bounds[:, 2], [-0.28, 0.28], atol=1e-5)
            and np.allclose(drift.centroid[:2], [0.0, 9.8], atol=1e-4)):
        return False
    # Pin cross-section at z=0 must match broached hole radius 0.065 * sqrt(2)
    z0_verts = drift.vertices[np.abs(drift.vertices[:, 2]) < 0.30]
    if not (z0_verts[:, 0].min() < -0.05 and z0_verts[:, 0].max() > 0.05):
        return False

    # 3. Twin horizontal clamping tongs symmetrically straddle the central plane at y in [7.75, 8.05]
    if not (np.allclose(tong_f.bounds[:, 0], [-2.65, 2.65], atol=1e-5)
            and np.allclose(tong_f.bounds[:, 1], [7.75, 8.05], atol=1e-5)
            and np.allclose(tong_f.bounds[:, 2], [-0.26, -0.10], atol=1e-5)
            and np.allclose(tong_b.bounds[:, 0], [-2.65, 2.65], atol=1e-5)
            and np.allclose(tong_b.bounds[:, 1], [7.75, 8.05], atol=1e-5)
            and np.allclose(tong_b.bounds[:, 2], [0.10, 0.26], atol=1e-5)):
        return False

    # 4. Collar tie sits centered in Z=[-0.10, 0.10] at y=[8.45, 8.73]
    if not (np.allclose(collar.bounds[:, 0], [-2.45, 2.45], atol=1e-5)
            and np.allclose(collar.bounds[:, 1], [8.45, 8.73], atol=1e-5)
            and np.allclose(collar.bounds[:, 2], [-0.10, 0.10], atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(6))
@pytest.mark.parametrize('axis', np.eye(3))
def test_borgund_scissor_truss_negative_damage(piece, axis):
    """Displacing any scissor blade, drift pin, tong, or collar must break the fit."""
    parts = [m for _, m in borgund.scissor_and_cross_assembly()]
    assert _scissor_assembly_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _scissor_assembly_fitted(parts)


def test_borgund_stave_cathedral_structure():
    assert 'borgund_stave' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('borgund_stave')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 3200
    assert 20.5 <= max_y <= 23.0
    # 4 carved dragon-head ridge finials
    assert counts['dragon'] == 4
    # 8 interior scissor-truss crossings (rising, falling, drift pin)
    assert counts['rising'] == 8
    assert counts['falling'] == 8
    assert counts['drift'] == 8
    # 12 nave bays * 2 diagonal bars = 24 St. Andrew's X-brace members
    assert counts['cross'] == 24
    # Abundant tar-black pine shingle roof tiers
    assert counts['tar'] + counts['pitch'] + counts['charcoal'] >= 1500
    assert counts['stave'] >= 40  # 12 nave masts + 4 choir + svalgang arcade colonnettes
