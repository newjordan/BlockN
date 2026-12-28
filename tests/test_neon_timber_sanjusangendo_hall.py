"""Structural and precision-joinery verification for Kyoto Sanjusangendo Temple Hall."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_sanjusangendo_hall as sanju
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_wayo_joint(parts):
    """Verify exact Wayo column tenon, daito block, mitsuto hijiki/makito bracket, rainbow koryo, kaerumata & purlin."""
    hashira = trimesh.util.concatenate([m for r, m in parts if r == 'hashira'])
    daito = trimesh.util.concatenate([m for r, m in parts if r == 'daito'])
    hijiki = trimesh.util.concatenate([m for r, m in parts if r == 'hijiki'])
    makito = trimesh.util.concatenate([m for r, m in parts if r == 'makito'])
    koryo = trimesh.util.concatenate([m for r, m in parts if r == 'koryo'])
    kae = trimesh.util.concatenate([m for r, m in parts if r == 'kaerumata'])
    purlin = trimesh.util.concatenate([m for r, m in parts if r == 'purlin'])

    # Vermilion column tenon seated strictly inside daito mortise at y=2.02!
    assert abs(hashira.bounds[1][1] - 2.02) < 1e-4
    assert abs(hashira.centroid[0]) < 1e-4 and abs(hashira.centroid[2]) < 1e-4
    assert abs(daito.bounds[0][1] - 1.78) < 1e-4 and abs(daito.bounds[1][1] - 2.12) < 1e-4
    assert abs(daito.centroid[0]) < 1e-4 and abs(daito.centroid[2]) < 1e-4

    # Mitsuto bracket arm (hijiki) & 3 bearing blocks (makito) stacked cleanly at y=2.12..2.34 & y=2.34..2.50!
    assert abs(hijiki.bounds[0][1] - 2.12) < 1e-4 and abs(hijiki.bounds[1][1] - 2.34) < 1e-4
    assert abs(hijiki.centroid[0]) < 1e-4 and abs(hijiki.centroid[2]) < 1e-4
    assert np.allclose(makito.centroid, [0.0, 2.42, 0.0], atol=1e-4)

    # Rainbow koryo beam & sculpted frog-leg kaerumata strut seated cleanly at y=2.50..2.86 & y=2.86..3.44!
    assert abs(koryo.bounds[0][1] - 2.50) < 1e-4 and abs(koryo.bounds[1][1] - 2.86) < 1e-4
    assert abs(koryo.centroid[0]) < 1e-4 and abs(koryo.centroid[2]) < 1e-4
    assert abs(kae.bounds[0][1] - 2.86) < 1e-4 and abs(kae.bounds[1][1] - 3.44) < 1e-4
    assert abs(kae.centroid[0]) < 1e-4 and abs(kae.centroid[2]) < 1e-4

    # Longitudinal roof purlin seated squarely on kaerumata crown at (0.0, 3.58, 0.0)!
    assert np.allclose(purlin.centroid, [0.0, 3.58, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'sanjusangendo_hall' in STREAMS
    parts = list(builder('sanjusangendo_hall')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('granite', 'plaster', 'hashira', 'daito', 'hijiki', 'koryo', 'kaerumata', 'tile', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    width = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert width > 74.0
    assert height > 17.0


def test_wayo_joint_valid_and_watertight():
    parts = list(sanju.wayo_koryo_kaerumata_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_wayo_joint(parts)


@pytest.mark.parametrize('target_role', ['hashira', 'daito', 'hijiki', 'makito', 'koryo', 'kaerumata', 'purlin'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_wayo_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in sanju.wayo_koryo_kaerumata_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_wayo_joint(damaged)
