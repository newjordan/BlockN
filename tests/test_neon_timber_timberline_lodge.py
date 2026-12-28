"""Structural and precision-joinery verification for Oregon Mount Hood Timberline Lodge."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_timberline_lodge as lodge
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_cascadian_joint(parts):
    """Verify exact Ponderosa pine column housing, Douglas-fir girder seat, knee-brace, iron strap & hex bolts."""
    col = trimesh.util.concatenate([m for r, m in parts if r == 'column'])
    girder = trimesh.util.concatenate([m for r, m in parts if r == 'girder'])
    kb = trimesh.util.concatenate([m for r, m in parts if r == 'knee_brace'])
    strap = trimesh.util.concatenate([m for r, m in parts if r == 'iron_strap'])
    bolt = trimesh.util.concatenate([m for r, m in parts if r == 'bolt'])

    # Giant Ponderosa pine column centered at x=0, z=0, y=[0.0, 2.52]!
    assert abs(col.bounds[0][0] - (-0.26)) < 1e-4 and abs(col.bounds[1][0] - 0.26) < 1e-4
    assert abs(col.bounds[0][1] - 0.00) < 1e-4 and abs(col.bounds[1][1] - 2.52) < 1e-4
    assert abs(col.centroid[2]) < 1e-4

    # Douglas fir girder seated strictly inside housing pocket at x=[0.12, 1.55], y=[1.62, 1.98], z=[-0.12, 0.12]!
    assert np.allclose(girder.centroid, [0.835, 1.80, 0.0], atol=1e-4)

    # Angled Cascadian knee-brace bearing cleanly against column (x=0.26) and girder soffit (y=1.62)!
    assert abs(kb.bounds[0][0] - 0.26) < 1e-4 and abs(kb.bounds[1][1] - 1.62) < 1e-4
    assert abs(kb.centroid[2]) < 1e-4

    # Forged wrought-iron saddle-straps centered vertically on girder midline (y=1.80, z=0.0)!
    assert abs(strap.bounds[0][0] - (-0.26)) < 1e-4 and abs(strap.bounds[1][0] - 0.92) < 1e-4
    assert abs(strap.centroid[1] - 1.80) < 1e-4 and abs(strap.centroid[2]) < 1e-4

    # Twin forged iron bolts centered strictly at (0.62, 1.80, 0.0)!
    assert np.allclose(bolt.centroid, [0.62, 1.80, 0.0], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'timberline_lodge' in STREAMS
    parts = list(builder('timberline_lodge')())
    assert len(parts) > 900
    roles = {r for r, _ in parts}
    for req in ('snow', 'basalt', 'column', 'girder', 'cedar', 'iron_strap', 'glass', 'ember', 'shake'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    width = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    assert height > 23.0
    assert width > 44.0


def test_cascadian_joint_valid_and_watertight():
    parts = list(lodge.cascadian_log_iron_strap_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_cascadian_joint(parts)


@pytest.mark.parametrize('target_role', ['column', 'girder', 'knee_brace', 'iron_strap', 'bolt'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_cascadian_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in lodge.cascadian_log_iron_strap_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_cascadian_joint(damaged)
