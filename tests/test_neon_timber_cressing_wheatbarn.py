"""Structural and precision-joinery verification for Cressing Temple Knights Templar Wheat Barn."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_cressing_wheatbarn as barn
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_templar_joint(parts):
    """Verify exact jowled arcade post tenon, arcade plate cog, tie-beam seat, passing-brace & drawbore pegs."""
    post = trimesh.util.concatenate([m for r, m in parts if r == 'post'])
    plate = trimesh.util.concatenate([m for r, m in parts if r == 'arcade_plate'])
    tie = trimesh.util.concatenate([m for r, m in parts if r == 'tie_beam'])
    brace = trimesh.util.concatenate([m for r, m in parts if r == 'passing_brace'])
    peg = trimesh.util.concatenate([m for r, m in parts if r == 'peg'])

    # Jowled oak arcade post top tenon seated precisely at y=2.38 inside arcade plate!
    assert abs(post.bounds[1][1] - 2.38) < 1e-4
    assert abs(post.centroid[0]) < 1e-4 and abs(post.centroid[2]) < 1e-4
    assert abs(plate.bounds[0][1] - 2.10) < 1e-4 and abs(plate.bounds[1][1] - 2.46) < 1e-4
    assert abs(plate.centroid[0]) < 1e-4 and abs(plate.centroid[2]) < 1e-4

    # Transverse cambered oak tie-beam cogged cleanly across plate at y=[2.40, 2.78], z=[-0.14, 0.14]!
    assert np.allclose(tie.centroid, [0.0, 2.59, 0.0], atol=1e-4)

    # Continuous 13th-century diagonal passing-brace seated strictly on z=[-0.30, -0.16]!
    assert abs(brace.bounds[0][2] - (-0.30)) < 1e-4 and abs(brace.bounds[1][2] - (-0.16)) < 1e-4
    assert abs(brace.bounds[0][0] - (-1.28)) < 1e-4 and abs(brace.bounds[0][1] - 0.90) < 1e-4

    # Twin oak drawbore locking pegs centered cleanly at (0.21, 2.39, -0.12)!
    assert np.allclose(peg.centroid, [0.21, 2.39, -0.12], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'cressing_wheatbarn' in STREAMS
    parts = list(builder('cressing_wheatbarn')())
    assert len(parts) > 1400
    roles = {r for r, _ in parts}
    for req in ('brick', 'weatherboard', 'post', 'arcade_plate', 'tie_beam', 'passing_brace', 'oakLight', 'tile', 'ridge'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    length = float(all_b[:, 1, 2].max() - all_b[:, 0, 2].min())
    assert height > 14.0
    assert length > 40.0


def test_templar_joint_valid_and_watertight():
    parts = list(barn.templar_passing_brace_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_templar_joint(parts)


@pytest.mark.parametrize('target_role', ['post', 'arcade_plate', 'tie_beam', 'passing_brace', 'peg'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_templar_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in barn.templar_passing_brace_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_templar_joint(damaged)
