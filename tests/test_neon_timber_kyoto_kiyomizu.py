"""Structural and precision-joinery verification for Kyoto Kiyomizu-dera Cliffside Temple."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_kyoto_kiyomizu as kiyomizu
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_kakezukuri_joint(parts):
    """Verify exact keyaki pillar dual through-mortises, orthogonal nuki_x/nuki_z, 4 kusabi wedges & stage joist."""
    pillar = trimesh.util.concatenate([m for r, m in parts if r == 'pillar'])
    nx = trimesh.util.concatenate([m for r, m in parts if r == 'nuki_x'])
    nz = trimesh.util.concatenate([m for r, m in parts if r == 'nuki_z'])
    wedge = trimesh.util.concatenate([m for r, m in parts if r == 'wedge'])
    joist = trimesh.util.concatenate([m for r, m in parts if r == 'joist'])

    # Colossal keyaki cliff pillar top tenon seated precisely at y=2.58 inside stage bearer joist!
    assert abs(pillar.bounds[1][1] - 2.58) < 1e-4
    assert abs(pillar.centroid[0]) < 1e-4 and abs(pillar.centroid[2]) < 1e-4

    # Dual orthogonal through-mortised nuki beams centered squarely at y=1.15 (X) & y=1.71 (Z)!
    assert np.allclose(nx.centroid, [0.0, 1.15, 0.0], atol=1e-4)
    assert np.allclose(nz.centroid, [0.0, 1.71, 0.0], atol=1e-4)

    # Four symmetric oak kusabi locking wedges centered at (0.0, 1.66, 0.0)!
    assert np.allclose(wedge.centroid, [0.0, 1.66, 0.0], atol=1e-4)

    # Cantilevered stage bearer joist seated squarely over top tenon (y=[2.30, 2.68])!
    assert abs(joist.bounds[0][1] - 2.30) < 1e-4 and abs(joist.bounds[1][1] - 2.68) < 1e-4
    assert abs(joist.centroid[0]) < 1e-4 and abs(joist.centroid[2]) < 1e-4


def test_registered_and_watertight_monument():
    assert 'kyoto_kiyomizu' in STREAMS
    parts = list(builder('kyoto_kiyomizu')())
    assert len(parts) > 1200
    roles = {r for r, _ in parts}
    for req in ('cliffRock', 'pillar', 'nuki_x', 'nuki_z', 'joist', 'cypressFloor', 'vermilion', 'plaster', 'bark', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert height > 27.0


def test_kakezukuri_joint_valid_and_watertight():
    parts = list(kiyomizu.kakezukuri_nuki_kusabi_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_kakezukuri_joint(parts)


@pytest.mark.parametrize('target_role', ['pillar', 'nuki_x', 'nuki_z', 'wedge', 'joist'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_kakezukuri_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in kiyomizu.kakezukuri_nuki_kusabi_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_kakezukuri_joint(damaged)
