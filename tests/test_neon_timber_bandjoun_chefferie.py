"""Structural and precision-joinery verification for Bandjoun Royal Chefferie Great Hall (Nemo)."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_bandjoun_chefferie as bandjoun
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_bamileke_joint(parts):
    """Verify exact mortise/tenon, bamboo half-lap, rafter birdsmouth, and collar-peg alignment."""
    iroko = trimesh.util.concatenate([m for r, m in parts if r == 'iroko'])
    lintel = trimesh.util.concatenate([m for r, m in parts if r == 'lintel'])
    bx = trimesh.util.concatenate([m for r, m in parts if r == 'bamboo_x'])
    bz = trimesh.util.concatenate([m for r, m in parts if r == 'bamboo_z'])
    rafter = trimesh.util.concatenate([m for r, m in parts if r == 'rafter'])
    peg = trimesh.util.concatenate([m for r, m in parts if r == 'peg'])

    # Column tenon top seated precisely at y=2.12 inside lintel mortise!
    assert abs(iroko.bounds[1][1] - 2.12) < 1e-4
    assert abs(lintel.bounds[0][1] - 1.84) < 1e-4
    assert abs(lintel.bounds[1][1] - 2.20) < 1e-4
    assert abs(iroko.centroid[0]) < 1e-4 and abs(iroko.centroid[2]) < 1e-4
    assert abs(lintel.centroid[0]) < 1e-4 and abs(lintel.centroid[2]) < 1e-4

    # Crossed raffia-bamboo lattice half-lap meeting squarely at x=0, y=1.03, z=-0.22!
    assert abs(bx.centroid[0]) < 1e-4
    assert abs(bx.centroid[1] - 1.03) < 1e-4
    assert abs(bz.centroid[0]) < 1e-4 and abs(bz.bounds[0][1] - 0.15) < 1e-4
    assert abs(bx.bounds[0][2] - (-0.28)) < 1e-4 and abs(bx.bounds[1][2] - (-0.16)) < 1e-4
    assert abs(bz.bounds[0][2] - (-0.28)) < 1e-4 and abs(bz.bounds[1][2] - (-0.16)) < 1e-4

    # Rafter seated on lintel saddle (x centered at 0, y_min ~ 1.32, z centered ~ 0.05)
    assert abs(rafter.centroid[0]) < 1e-4
    assert abs(rafter.bounds[0][1] - 1.32) < 1e-3
    assert abs(rafter.bounds[1][2] - 1.18) < 1e-3

    # Transverse hardwood collar-peg centered at (0, 2.25, 0)
    assert np.allclose(peg.centroid, [0.0, 2.25, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'bandjoun_chefferie' in STREAMS
    parts = list(builder('bandjoun_chefferie')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('basalt', 'iroko', 'irokoDark', 'lintel', 'bamboo_x', 'bamboo_z', 'rafter', 'thatch', 'crimson', 'ochre'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    width = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    assert height > 17.5
    assert width > 24.0


def test_bamileke_joint_valid_and_watertight():
    parts = list(bandjoun.bamileke_bamboo_column_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_bamileke_joint(parts)


@pytest.mark.parametrize('target_role', ['iroko', 'lintel', 'bamboo_x', 'bamboo_z', 'rafter', 'peg'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_bamileke_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in bandjoun.bamileke_bamboo_column_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_bamileke_joint(damaged)
