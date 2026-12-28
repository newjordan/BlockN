"""Structural and precision-joinery verification for Okinawa Ryukyu Shuri Castle Seiden Palace."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_shuri_seiden as shuri
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_ryukyu_joint(parts):
    """Verify exact vermilion column tenon, masu block, hijiki bracket, 3 koma blocks, keta & typhoon rafter."""
    col = trimesh.util.concatenate([m for r, m in parts if r == 'column'])
    masu = trimesh.util.concatenate([m for r, m in parts if r == 'masu'])
    hijiki = trimesh.util.concatenate([m for r, m in parts if r == 'hijiki'])
    koma = trimesh.util.concatenate([m for r, m in parts if r == 'koma'])
    keta = trimesh.util.concatenate([m for r, m in parts if r == 'keta'])
    taruki = trimesh.util.concatenate([m for r, m in parts if r == 'taruki'])

    # Vermilion column top tenon seated strictly inside masu block at y=2.06!
    assert abs(col.bounds[1][1] - 2.06) < 1e-4
    assert abs(col.centroid[0]) < 1e-4 and abs(col.centroid[2]) < 1e-4
    assert abs(masu.bounds[0][1] - 1.78) < 1e-4 and abs(masu.bounds[1][1] - 2.12) < 1e-4
    assert abs(masu.centroid[0]) < 1e-4 and abs(masu.centroid[2]) < 1e-4

    # Winged Ryukyu bracket arm & 3 bearing pads stacked cleanly at y=[2.12, 2.38] & y=[2.38, 2.54]!
    assert abs(hijiki.bounds[0][1] - 2.12) < 1e-4 and abs(hijiki.bounds[1][1] - 2.38) < 1e-4
    assert abs(hijiki.centroid[0]) < 1e-4 and abs(hijiki.centroid[2]) < 1e-4
    assert np.allclose(koma.centroid, [0.0, 2.46, 0.0], atol=1e-4)

    # Longitudinal vermilion eaves plate (keta) & sloped typhoon eave rafter (taruki)!
    assert np.allclose(keta.centroid, [0.0, 2.70, 0.0], atol=1e-4)
    assert abs(taruki.centroid[0]) < 1e-4
    assert abs(taruki.bounds[0][1] - 2.48) < 1e-3 and abs(taruki.bounds[1][2] - 1.36) < 1e-3


def test_registered_and_watertight_monument():
    assert 'shuri_seiden' in STREAMS
    parts = list(builder('shuri_seiden')())
    assert len(parts) > 1000
    roles = {r for r, _ in parts}
    for req in ('limestone', 'vermilion', 'column', 'masu', 'hijiki', 'keta', 'akagawara', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    width = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    assert height > 19.5
    assert width > 32.0


def test_ryukyu_joint_valid_and_watertight():
    parts = list(shuri.ryukyu_vermilion_bracket_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_ryukyu_joint(parts)


@pytest.mark.parametrize('target_role', ['column', 'masu', 'hijiki', 'koma', 'keta', 'taruki'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_ryukyu_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in shuri.ryukyu_vermilion_bracket_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_ryukyu_joint(damaged)
