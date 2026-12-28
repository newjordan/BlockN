"""Structural and precision-joinery verification for Izumo Taisha Honden Grand Sanctuary."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_izumo_taisha as izumo
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_uzubashira_joint(parts):
    """Verify exact 120-deg 3-log Uzubashira bundle geometry, central core pin, twin bronze bands & nuki girder."""
    la = trimesh.util.concatenate([m for r, m in parts if r == 'log_a'])
    lb = trimesh.util.concatenate([m for r, m in parts if r == 'log_b'])
    lc = trimesh.util.concatenate([m for r, m in parts if r == 'log_c'])
    core = trimesh.util.concatenate([m for r, m in parts if r == 'core_pin'])
    band = trimesh.util.concatenate([m for r, m in parts if r == 'band'])
    nuki = trimesh.util.concatenate([m for r, m in parts if r == 'nuki'])

    # Three colossal cypress trunks arranged at exact 120-deg triad (r=0.23) from y=0.0..2.40!
    r_c = 0.23
    for idx, m in enumerate((la, lb, lc)):
        ang = 2.0 * np.pi * idx / 3.0 + np.pi / 6.0
        assert np.allclose(m.centroid, [r_c * np.cos(ang), 1.20, r_c * np.sin(ang)], atol=1e-3)

    # Central shear-core dowel seated strictly along central tri-seam axis (0, 1.275, 0)!
    assert np.allclose(core.centroid, [0.0, 1.275, 0.0], atol=1e-3)

    # Twin clamping hoop bands centered symmetrically at (0, 1.19, 0)!
    assert np.allclose(band.centroid, [0.0, 1.19, 0.0], atol=1e-3)

    # Horizontal hinoki tie-girder bearing cleanly against outer collar face at (0, 1.22, -0.52)!
    assert np.allclose(nuki.centroid, [0.0, 1.22, -0.52], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'izumo_taisha' in STREAMS
    parts = list(builder('izumo_taisha')())
    assert len(parts) > 1400
    roles = {r for r, _ in parts}
    for req in ('gravel', 'hinoki', 'heartPillar', 'nuki', 'straw', 'bark', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert height > 26.0


def test_uzubashira_joint_valid_and_watertight():
    parts = list(izumo.izumo_uzubashira_bundled_column_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_uzubashira_joint(parts)


@pytest.mark.parametrize('target_role', ['log_a', 'log_b', 'log_c', 'core_pin', 'band', 'nuki'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_uzubashira_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in izumo.izumo_uzubashira_bundled_column_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_uzubashira_joint(damaged)
