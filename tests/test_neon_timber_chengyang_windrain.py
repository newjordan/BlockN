"""Structural and precision-joinery verification for Chengyang Five-Pavilion Dong Wind-and-Rain Bridge."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_chengyang_windrain as chengyang
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_dong_joint(parts):
    """Verify exact chuandou column through-mortise, chuanfang tie, eave_plate, upturned feiyan & locking peg."""
    col = trimesh.util.concatenate([m for r, m in parts if r == 'column'])
    chuan = trimesh.util.concatenate([m for r, m in parts if r == 'chuanfang'])
    plate = trimesh.util.concatenate([m for r, m in parts if r == 'eave_plate'])
    feiyan = trimesh.util.concatenate([m for r, m in parts if r == 'feiyan'])
    peg = trimesh.util.concatenate([m for r, m in parts if r == 'peg'])

    # Pavilion column top tenon seated strictly inside eave_plate mortise at y=2.42!
    assert abs(col.bounds[1][1] - 2.42) < 1e-4
    assert abs(col.centroid[0]) < 1e-4 and abs(col.centroid[2]) < 1e-4

    # Transverse chuandou through-tie beam threading squarely through column at (0.0, 1.215, 0.0)!
    assert np.allclose(chuan.centroid, [0.0, 1.215, 0.0], atol=1e-4)

    # Longitudinal eave plate seated over column tenon at y=[2.14, 2.50]!
    assert abs(plate.bounds[0][1] - 2.14) < 1e-4 and abs(plate.bounds[1][1] - 2.50) < 1e-4
    assert abs(plate.centroid[0]) < 1e-4 and abs(plate.centroid[2]) < 1e-4

    # Upturned flying eave rafter seated cleanly atop eave_plate (y_min=2.50, z_max=1.32)!
    assert abs(feiyan.bounds[0][1] - 2.50) < 1e-4 and abs(feiyan.bounds[1][2] - 1.32) < 1e-4
    assert abs(feiyan.centroid[0]) < 1e-4

    # Transverse hardwood locking peg centered strictly at (0.0, 1.215, 0.24)!
    assert np.allclose(peg.centroid, [0.0, 1.215, 0.24], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'chengyang_windrain' in STREAMS
    parts = list(builder('chengyang_windrain')())
    assert len(parts) > 1200
    roles = {r for r, _ in parts}
    for req in ('river', 'stone', 'fir', 'column', 'chuanfang', 'crimson', 'tile', 'ridgeWhite', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    span_x = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    assert height > 22.0
    assert span_x > 64.0


def test_dong_joint_valid_and_watertight():
    parts = list(chengyang.dong_chuandou_cantilever_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_dong_joint(parts)


@pytest.mark.parametrize('target_role', ['column', 'chuanfang', 'eave_plate', 'feiyan', 'peg'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_dong_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in chengyang.dong_chuandou_cantilever_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_dong_joint(damaged)
