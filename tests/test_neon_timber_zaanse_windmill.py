"""Structural & joinery verification tests for Dutch Zaanse Schans Octagonal Smock Windmill."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_zaanse_windmill as mill
from core.architecture.neon_timber_monuments import STREAMS, builder


def _cogwheel_joint_fitted(parts):
    """Verify exact mortise seating of wooden cogwheel rim, oak spoke, 3 applewood cogs & rear pins."""
    rim_parts = parts[:7]
    spoke = parts[7]
    cogs_pins = parts[8:]
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Rim felloe envelope spans X=[-0.95, 0.95], Y=[0.0, 0.42], Z=[-0.16, 0.16]
    if not (np.isclose(min(m.bounds[0, 0] for m in rim_parts), -0.95, atol=1e-5)
            and np.isclose(max(m.bounds[1, 0] for m in rim_parts), 0.95, atol=1e-5)
            and np.isclose(min(m.bounds[0, 1] for m in rim_parts), 0.0, atol=1e-5)
            and np.isclose(max(m.bounds[1, 1] for m in rim_parts), 0.42, atol=1e-5)):
        return False

    # 2. Radial oak spoke seats squarely inside bottom rim mortise x=[-0.12, 0.12], y=[-1.15, 0.14]
    if not np.allclose(spoke.bounds, [[-0.16, -1.15, -0.13], [0.16, 0.14, 0.13]], atol=1e-5):
        return False
    tenon = spoke.vertices[np.isclose(spoke.vertices[:, 1], 0.14, atol=1e-5)]
    if not (len(tenon) >= 4 and np.allclose([tenon[:, 0].min(), tenon[:, 0].max()], [-0.12, 0.12], atol=1e-5)):
        return False

    # 3. Three applewood gear teeth (kammen) & rear locking pins seated cleanly at x = -0.55, 0.0, +0.55
    for idx, cx in enumerate((-0.55, 0.0, 0.55)):
        cog = cogs_pins[2 * idx]
        pin = cogs_pins[2 * idx + 1]
        if not np.allclose(cog.bounds, [[cx - 0.07, 0.11, -0.32], [cx + 0.07, 0.31, 0.46]], atol=1e-5):
            return False
        if not np.allclose(pin.bounds, [[cx - 0.10, 0.17, -0.27], [cx + 0.10, 0.25, -0.21]], atol=1e-5):
            return False

    return True


@pytest.mark.parametrize('piece', range(7, 14))
@pytest.mark.parametrize('axis', np.eye(3))
def test_zaanse_cogwheel_negative_damage(piece, axis):
    """Displacing the oak spoke, any applewood gear cog, or rear locking pin must break the fit."""
    parts = [m for _, m in mill.dutch_cogwheel_joint()]
    assert _cogwheel_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _cogwheel_joint_fitted(parts)


def test_zaanse_smock_windmill_structure():
    assert 'zaanse_windmill' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('zaanse_windmill')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 2700
    assert 28.0 <= max_y <= 32.0  # Towering 25.2 m lattice sail tip apex!
    # 4 sail arms * 16 lattice bars + 12 laths + 4 sailcloths
    assert counts['sailStock'] == 4
    assert counts['sail'] == 4
    # Complete interior all-wooden gear train (brake wheel + wallower + spur wheel cogs + 2 millstones!)
    assert counts['cog'] == 20 + 12 + 16
    assert counts['millstone'] == 2
    assert counts['thatch'] + counts['thatchDark'] >= 2200
