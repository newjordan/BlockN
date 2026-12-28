"""Structural and precision-joinery verification for Aotearoa Maori Carved Totara Wharenui."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_maori_wharenui as wharenui
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_wharenui_joint(parts):
    """Verify exact poutokomanawa heart-post tenon, tahuhu ridgepole, twin heke rafters, kaho & locking pin."""
    post = trimesh.util.concatenate([m for r, m in parts if r == 'poutokomanawa'])
    tahuhu = trimesh.util.concatenate([m for r, m in parts if r == 'tahuhu'])
    hl = trimesh.util.concatenate([m for r, m in parts if r == 'heke_l'])
    hr = trimesh.util.concatenate([m for r, m in parts if r == 'heke_r'])
    kaho = trimesh.util.concatenate([m for r, m in parts if r == 'kaho'])
    pin = trimesh.util.concatenate([m for r, m in parts if r == 'pin'])

    # Heart-post top tenon seated precisely at y=2.14 inside tahuhu underside mortise!
    assert abs(post.bounds[1][1] - 2.14) < 1e-4
    assert abs(post.centroid[0]) < 1e-4 and abs(post.centroid[2]) < 1e-4
    assert abs(tahuhu.bounds[0][1] - 1.84) < 1e-4 and abs(tahuhu.bounds[1][1] - 2.38) < 1e-4
    assert abs(tahuhu.centroid[0]) < 1e-4 and abs(tahuhu.centroid[2]) < 1e-4

    # Left & right heke rafter plumb shoulders bearing flush against tahuhu flanks (x = -0.18 & +0.18)!
    assert abs(hl.bounds[1][0] - (-0.18)) < 1e-4 and abs(hl.bounds[1][1] - 2.34) < 1e-4 and abs(hl.centroid[2]) < 1e-4
    assert abs(hr.bounds[0][0] - 0.18) < 1e-4 and abs(hr.bounds[1][1] - 2.34) < 1e-4 and abs(hr.centroid[2]) < 1e-4

    # Longitudinal kaho purlin batten centered squarely at (0.86, 2.00, 0.0)!
    assert np.allclose(kaho.centroid, [0.86, 2.00, 0.0], atol=1e-4)

    # Transverse totara locking pin centered squarely through tenon at (0.0, 2.00, 0.0)!
    assert np.allclose(pin.centroid, [0.0, 2.00, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'maori_wharenui' in STREAMS
    parts = list(builder('maori_wharenui')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('totara', 'tahuhu', 'poutokomanawa', 'ochreRed', 'heke_l', 'heke_r', 'kaho', 'reedCream', 'paua', 'roof'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    length = float(all_b[:, 1, 2].max() - all_b[:, 0, 2].min())
    assert height > 10.0
    assert length > 24.0


def test_wharenui_joint_valid_and_watertight():
    parts = list(wharenui.maori_tahuhu_heke_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_wharenui_joint(parts)


@pytest.mark.parametrize('target_role', ['poutokomanawa', 'tahuhu', 'heke_l', 'heke_r', 'kaho', 'pin'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_wharenui_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in wharenui.maori_tahuhu_heke_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_wharenui_joint(damaged)
