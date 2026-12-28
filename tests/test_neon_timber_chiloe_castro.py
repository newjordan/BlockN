"""Structural and precision-joinery verification for Iglesia San Francisco de Castro (Chiloe, Chile)."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_chiloe_castro as castro
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_cuaderna_joint(parts):
    """Verify exact mortise-tenon column seat, wall-plate saddle, scarfed cuaderna ribs, trunnels & strut."""
    coigue = trimesh.util.concatenate([m for r, m in parts if r == 'coigue'])
    alerce = trimesh.util.concatenate([m for r, m in parts if r == 'alerce'])
    rib_a = trimesh.util.concatenate([m for r, m in parts if r == 'cuaderna_a'])
    rib_b = trimesh.util.concatenate([m for r, m in parts if r == 'cuaderna_b'])
    trunnel = trimesh.util.concatenate([m for r, m in parts if r == 'trunnel'])
    strut = trimesh.util.concatenate([m for r, m in parts if r == 'strut'])

    # Column tenon top seated precisely at y=1.98 inside wall-plate mortise!
    assert abs(coigue.bounds[1][1] - 1.98) < 1e-4
    assert abs(coigue.centroid[0]) < 1e-4 and abs(coigue.centroid[2]) < 1e-4
    assert abs(alerce.bounds[0][1] - 1.66) < 1e-4 and abs(alerce.bounds[1][1] - 2.12) < 1e-4
    assert abs(alerce.centroid[0]) < 1e-4 and abs(alerce.centroid[2]) < 1e-4

    # Scarfed twin laminated ship-rib cheeks meeting cleanly across the z=0.0 scarf plane!
    assert abs(rib_a.bounds[1][2] - 0.0) < 1e-4 and abs(rib_b.bounds[0][2] - 0.0) < 1e-4
    assert abs(rib_a.bounds[0][1] - 2.04) < 1e-4 and abs(rib_a.bounds[0][0] - (-0.18)) < 1e-4
    assert abs(rib_b.bounds[0][1] - 2.26) < 1e-4 and abs(rib_b.bounds[1][0] - 1.38) < 1e-4

    # Twin luma hardwood trunnel dowels centered cleanly on the scarf overlap (0.42, 2.64, 0.0)
    assert np.allclose(trunnel.centroid, [0.42, 2.64, 0.0], atol=1e-3)

    # Inclined roof-plate brace strut centered cleanly on (-0.67, 1.69, 0.0)
    assert np.allclose(strut.centroid, [-0.67, 1.69, 0.0], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'chiloe_castro' in STREAMS
    parts = list(builder('chiloe_castro')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('stone', 'yellow', 'violet', 'roof', 'alerce', 'coigue', 'cuaderna_a', 'cuaderna_b', 'glass', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    length = float(all_b[:, 1, 2].max() - all_b[:, 0, 2].min())
    assert height > 40.0
    assert length > 42.0


def test_cuaderna_joint_valid_and_watertight():
    parts = list(castro.chiloe_shipwright_cuaderna_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_cuaderna_joint(parts)


@pytest.mark.parametrize('target_role', ['coigue', 'alerce', 'cuaderna_a', 'cuaderna_b', 'trunnel', 'strut'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_cuaderna_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in castro.chiloe_shipwright_cuaderna_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_cuaderna_joint(damaged)
