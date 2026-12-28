"""Structural and precision-joinery verification for Guyana St. George's Greenheart Cathedral."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_st_georges_georgetown as george
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_greenheart_joint(parts):
    """Verify exact greenheart pier tenon, Gothic capital, twin arcade arches, king-strut, tie-beam & bolt."""
    pier = trimesh.util.concatenate([m for r, m in parts if r == 'pier'])
    cap = trimesh.util.concatenate([m for r, m in parts if r == 'capital'])
    al = trimesh.util.concatenate([m for r, m in parts if r == 'arch_l'])
    ar = trimesh.util.concatenate([m for r, m in parts if r == 'arch_r'])
    kp = trimesh.util.concatenate([m for r, m in parts if r == 'king_post'])
    tie = trimesh.util.concatenate([m for r, m in parts if r == 'tie'])
    bolt = trimesh.util.concatenate([m for r, m in parts if r == 'bolt'])

    # Greenheart pier top tenon seated strictly inside Gothic capital at y=2.12!
    assert abs(pier.bounds[1][1] - 2.12) < 1e-4
    assert abs(pier.centroid[0]) < 1e-4 and abs(pier.centroid[2]) < 1e-4
    assert abs(cap.bounds[0][1] - 1.84) < 1e-4 and abs(cap.bounds[1][1] - 2.18) < 1e-4
    assert abs(cap.centroid[0]) < 1e-4 and abs(cap.centroid[2]) < 1e-4

    # Twin Gothic springer arches seated cleanly on capital crown (y=2.18) flanking king-strut (x=+/-0.14)!
    assert abs(al.bounds[1][0] - (-0.14)) < 1e-4 and abs(al.bounds[0][1] - 2.18) < 1e-4 and abs(al.centroid[2]) < 1e-4
    assert abs(ar.bounds[0][0] - 0.14) < 1e-4 and abs(ar.bounds[0][1] - 2.18) < 1e-4 and abs(ar.centroid[2]) < 1e-4

    # Clerestory king-strut & upper wall-plate tie-beam aligned squarely on (0, 2.565, 0) & (0, 3.115, 0)!
    assert np.allclose(kp.centroid, [0.0, 2.565, 0.0], atol=1e-4)
    assert np.allclose(tie.centroid, [0.0, 3.115, 0.0], atol=1e-4)
    assert np.allclose(bolt.centroid, [0.0, 2.55, 0.0], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'st_georges_georgetown' in STREAMS
    parts = list(builder('st_georges_georgetown')())
    assert len(parts) > 1000
    roles = {r for r, _ in parts}
    for req in ('plinth', 'ivory', 'slate', 'pier', 'capital', 'arch_l', 'arch_r', 'crabwood', 'glassBlue', 'glassRed', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert height > 43.0


def test_greenheart_joint_valid_and_watertight():
    parts = list(george.greenheart_hurricane_brace_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_greenheart_joint(parts)


@pytest.mark.parametrize('target_role', ['pier', 'capital', 'arch_l', 'arch_r', 'king_post', 'tie', 'bolt'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_greenheart_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in george.greenheart_hurricane_brace_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_greenheart_joint(damaged)
