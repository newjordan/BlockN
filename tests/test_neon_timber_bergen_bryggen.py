"""Structural and precision-joinery verification for Norway Bergen Bryggen Hanseatic Wharf."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_bergen_bryggen as bryggen
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_hanseatic_joint(parts):
    """Verify exact pine post tenon, notched wall-plate, cogged tie-beam, hoist beam, knee-brace & pulley."""
    post = trimesh.util.concatenate([m for r, m in parts if r == 'post'])
    plate = trimesh.util.concatenate([m for r, m in parts if r == 'plate'])
    tie = trimesh.util.concatenate([m for r, m in parts if r == 'tie_beam'])
    hoist = trimesh.util.concatenate([m for r, m in parts if r == 'hoist_beam'])
    brace = trimesh.util.concatenate([m for r, m in parts if r == 'brace'])
    pulley = trimesh.util.concatenate([m for r, m in parts if r == 'pulley'])

    # Pine post tenon seated strictly inside wall-plate underside mortise at y=2.12!
    assert abs(post.bounds[1][1] - 2.12) < 1e-4
    assert abs(post.centroid[0]) < 1e-4 and abs(post.centroid[2]) < 1e-4
    assert abs(plate.bounds[0][1] - 1.84) < 1e-4 and abs(plate.bounds[1][1] - 2.20) < 1e-4
    assert abs(plate.centroid[0]) < 1e-4 and abs(plate.centroid[2]) < 1e-4

    # Transverse loft tie-beam cogged cleanly into wall-plate at y=[2.14, 2.48]!
    assert np.allclose(tie.centroid, [0.0, 2.31, 0.0], atol=1e-4)

    # Cantilevered cargo hoist beam projecting outward along -Z (z=[-1.35, 0.95], y=[2.48, 2.78])!
    assert np.allclose(hoist.centroid, [0.0, 2.63, -0.20], atol=1e-4)

    # Hoist support knee-brace & suspended cargo pulley wheel aligned on x=0!
    assert np.allclose(brace.centroid, [0.0, 2.055, -0.50], atol=1e-3)
    assert np.allclose(pulley.centroid, [0.0, 2.24, -1.08], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'bergen_bryggen' in STREAMS
    parts = list(builder('bergen_bryggen')())
    assert len(parts) > 1200
    roles = {r for r, _ in parts}
    for req in ('fjord', 'post', 'plate', 'tie_beam', 'hoist_beam', 'pulley', 'crimson', 'ochre', 'mustard', 'cream', 'tileRed', 'tileSlate'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    width = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert width > 40.0
    assert height > 17.5


def test_hanseatic_joint_valid_and_watertight():
    parts = list(bryggen.hanseatic_hoist_gable_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_hanseatic_joint(parts)


@pytest.mark.parametrize('target_role', ['post', 'plate', 'tie_beam', 'hoist_beam', 'brace', 'pulley'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_hanseatic_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in bryggen.hanseatic_hoist_gable_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_hanseatic_joint(damaged)
