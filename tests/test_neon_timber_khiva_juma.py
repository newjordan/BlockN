"""Structural and precision-joinery verification for Khiva Juma Hypostyle Carved-Elm Mosque."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_khiva_juma as khiva
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_muqarnas_joint(parts):
    """Verify exact marble base, carved elm ustun tenon, muqarnas capital, winged qosh bolster, girder & rafters."""
    base = trimesh.util.concatenate([m for r, m in parts if r == 'stone_base'])
    ustun = trimesh.util.concatenate([m for r, m in parts if r == 'ustun'])
    muq = trimesh.util.concatenate([m for r, m in parts if r == 'muqarnas'])
    qosh = trimesh.util.concatenate([m for r, m in parts if r == 'qosh'])
    girder = trimesh.util.concatenate([m for r, m in parts if r == 'girder'])
    rafter = trimesh.util.concatenate([m for r, m in parts if r == 'rafter'])

    # Carved marble pedestal supporting ustun base strictly at y=0.46!
    assert abs(base.bounds[1][1] - 0.46) < 1e-4
    assert abs(base.centroid[0]) < 1e-4 and abs(base.centroid[2]) < 1e-4

    # Turned elm ustun shaft rising from y=0.46 to top centering tenon at y=2.22 inside muqarnas capital!
    assert abs(ustun.bounds[0][1] - 0.46) < 1e-4 and abs(ustun.bounds[1][1] - 2.22) < 1e-4
    assert abs(ustun.centroid[0]) < 1e-4 and abs(ustun.centroid[2]) < 1e-4
    assert abs(muq.bounds[0][1] - 1.96) < 1e-4 and abs(muq.bounds[1][1] - 2.36) < 1e-4
    assert abs(muq.centroid[0]) < 1e-4 and abs(muq.centroid[2]) < 1e-4

    # Winged qosh bolster seated cleanly on muqarnas crown (y=2.36..2.64)!
    assert abs(qosh.bounds[0][1] - 2.36) < 1e-4 and abs(qosh.bounds[1][1] - 2.64) < 1e-4
    assert abs(qosh.centroid[0]) < 1e-4 and abs(qosh.centroid[2]) < 1e-4

    # Primary cedar ceiling girder & transverse rafters seated strictly at y=2.64..2.94 & y=2.94..3.12!
    assert np.allclose(girder.centroid, [0.0, 2.79, 0.0], atol=1e-4)
    assert np.allclose(rafter.centroid, [0.0, 3.03, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'khiva_juma' in STREAMS
    parts = list(builder('khiva_juma')())
    assert len(parts) > 1200
    roles = {r for r, _ in parts}
    for req in ('brick', 'stone_base', 'ustun', 'muqarnas', 'qosh', 'girder', 'rafter', 'turquoise', 'cobalt', 'water', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert height > 30.0


def test_muqarnas_joint_valid_and_watertight():
    parts = list(khiva.khiva_muqarnas_ustun_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_muqarnas_joint(parts)


@pytest.mark.parametrize('target_role', ['stone_base', 'ustun', 'muqarnas', 'qosh', 'girder', 'rafter'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_muqarnas_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in khiva.khiva_muqarnas_ustun_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_muqarnas_joint(damaged)
