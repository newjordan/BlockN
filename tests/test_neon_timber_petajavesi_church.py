"""Structural and precision-joinery verification for Finland Petajavesi Old Log Church & Belfry."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_petajavesi_church as peta
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_nordic_log_joint(parts):
    """Verify exact 4-course saddle-notched interlocking pine log stack & twin concealed birch dowels."""
    lx0 = trimesh.util.concatenate([m for r, m in parts if r == 'log_x0'])
    lz0 = trimesh.util.concatenate([m for r, m in parts if r == 'log_z0'])
    lx1 = trimesh.util.concatenate([m for r, m in parts if r == 'log_x1'])
    lz1 = trimesh.util.concatenate([m for r, m in parts if r == 'log_z1'])
    dowel = trimesh.util.concatenate([m for r, m in parts if r == 'dowel'])

    # Interlocking half-height saddle step (0.18m per alternating course) strictly aligned on X/Z corner!
    assert abs(lx0.bounds[0][1] - 0.00) < 1e-4 and abs(lx0.bounds[1][1] - 0.36) < 1e-4
    assert abs(lx0.bounds[0][0] - (-0.55)) < 1e-4 and abs(lx0.centroid[2]) < 1e-4

    assert abs(lz0.bounds[0][1] - 0.18) < 1e-4 and abs(lz0.bounds[1][1] - 0.54) < 1e-4
    assert abs(lz0.bounds[0][2] - (-0.55)) < 1e-4 and abs(lz0.centroid[0]) < 1e-4

    assert abs(lx1.bounds[0][1] - 0.36) < 1e-4 and abs(lx1.bounds[1][1] - 0.72) < 1e-4
    assert abs(lx1.bounds[0][0] - (-0.55)) < 1e-4 and abs(lx1.centroid[2]) < 1e-4

    assert abs(lz1.bounds[0][1] - 0.54) < 1e-4 and abs(lz1.bounds[1][1] - 0.90) < 1e-4
    assert abs(lz1.bounds[0][2] - (-0.55)) < 1e-4 and abs(lz1.centroid[0]) < 1e-4

    # Twin birch shear-dowels centered cleanly at (0.36, 0.45, 0.36)!
    assert np.allclose(dowel.centroid, [0.36, 0.45, 0.36], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'petajavesi_church' in STREAMS
    parts = list(builder('petajavesi_church')())
    assert len(parts) > 1200
    roles = {r for r, _ in parts}
    for req in ('stone', 'lake', 'pine', 'pineWarm', 'redRib', 'trim', 'glass', 'shingle', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert height > 18.5


def test_nordic_log_joint_valid_and_watertight():
    parts = list(peta.nordic_double_notch_log_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_nordic_log_joint(parts)


@pytest.mark.parametrize('target_role', ['log_x0', 'log_z0', 'log_x1', 'log_z1', 'dowel'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_nordic_log_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in peta.nordic_double_notch_log_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_nordic_log_joint(damaged)
