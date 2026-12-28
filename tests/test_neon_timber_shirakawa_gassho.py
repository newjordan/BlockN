"""Structural and precision-joinery verification for Shirakawa-go Wada-ke Gassho-zukuri Mansion."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_shirakawa_gassho as gassho
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_gassho_joint(parts):
    """Verify exact half-lap scissor crossing, munagi V-cradle seat, collar tie, neso lashing & kusabi pin."""
    rl = trimesh.util.concatenate([m for r, m in parts if r == 'rafter_l'])
    rr = trimesh.util.concatenate([m for r, m in parts if r == 'rafter_r'])
    munagi = trimesh.util.concatenate([m for r, m in parts if r == 'munagi'])
    hari = trimesh.util.concatenate([m for r, m in parts if r == 'hari'])
    neso = trimesh.util.concatenate([m for r, m in parts if r == 'neso'])
    kusabi = trimesh.util.concatenate([m for r, m in parts if r == 'kusabi'])

    # Twin 60-deg gassho rafters meet strictly across the z=0.0 half-lap plane!
    assert abs(rl.bounds[1][2] - 0.0) < 1e-4 and abs(rr.bounds[0][2] - 0.0) < 1e-4
    assert abs(rl.bounds[0][0] - (-1.32)) < 1e-4 and abs(rl.bounds[0][1] - 0.14) < 1e-4
    assert abs(rr.bounds[1][0] - 1.32) < 1e-4 and abs(rr.bounds[0][1] - 0.14) < 1e-4

    # Longitudinal munagi ridgepole seated squarely at (0.0, 2.31, 0.0) in the upper V-cradle!
    assert np.allclose(munagi.centroid, [0.0, 2.31, 0.0], atol=1e-4)

    # Horizontal hari collar tie-beam centered cleanly at (0.0, 0.99, 0.0)
    assert np.allclose(hari.centroid, [0.0, 0.99, 0.0], atol=1e-4)

    # Twisted witch-hazel neso lashing collar clamping scissor neck at (0.0, 1.80, 0.0)
    assert np.allclose(neso.centroid, [0.0, 1.80, 0.0], atol=1e-4)

    # Central oak kusabi dowel locking scissor intersection at (0.0, 1.80, 0.0)
    assert np.allclose(kusabi.centroid, [0.0, 1.80, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'shirakawa_gassho' in STREAMS
    parts = list(builder('shirakawa_gassho')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('stone', 'cedar', 'cedarDark', 'chonabari', 'hari', 'munagi', 'shoji', 'tatami', 'ember', 'thatch'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    length = float(all_b[:, 1, 2].max() - all_b[:, 0, 2].min())
    assert height > 16.0
    assert length > 24.0


def test_gassho_joint_valid_and_watertight():
    parts = list(gassho.gassho_neso_scissor_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_gassho_joint(parts)


@pytest.mark.parametrize('target_role', ['rafter_l', 'rafter_r', 'munagi', 'hari', 'neso', 'kusabi'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_gassho_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in gassho.gassho_neso_scissor_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_gassho_joint(damaged)
