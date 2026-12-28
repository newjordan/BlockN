"""Structural and precision-joinery verification for Minangkabau Royal Rumah Gadang Palace."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_rumah_gadang as gadang
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_pasak_joint(parts):
    """Verify exact river-stone pad, through-mortise stilt column, rasuak girder, jariau joist & pasak wedges."""
    stone = trimesh.util.concatenate([m for r, m in parts if r == 'stone'])
    tonggak = trimesh.util.concatenate([m for r, m in parts if r == 'tonggak'])
    rasuak = trimesh.util.concatenate([m for r, m in parts if r == 'rasuak'])
    jariau = trimesh.util.concatenate([m for r, m in parts if r == 'jariau'])
    pasak = trimesh.util.concatenate([m for r, m in parts if r == 'pasak'])

    # River-stone pad seated strictly underneath stilt column base at y=0.28!
    assert np.allclose(stone.centroid, [0.0, 0.14, 0.0], atol=1e-4)
    assert abs(tonggak.bounds[0][1] - 0.28) < 1e-4 and abs(tonggak.bounds[1][1] - 2.35) < 1e-4
    assert abs(tonggak.centroid[0]) < 1e-4 and abs(tonggak.centroid[2]) < 1e-4

    # Longitudinal rasuak girder passing cleanly through column mortise (y=1.12..1.48, z=-0.09..0.09)!
    assert abs(rasuak.bounds[0][1] - 1.12) < 1e-4 and abs(rasuak.bounds[1][1] - 1.48) < 1e-4
    assert abs(rasuak.bounds[0][0] - (-1.45)) < 1e-4 and abs(rasuak.bounds[1][0] - 1.45) < 1e-4
    assert abs(rasuak.centroid[2]) < 1e-4

    # Transverse jariau floor joist seated strictly in cross-lap notch at x=[0.44, 0.68], y=[1.40, 1.72]!
    assert np.allclose(jariau.centroid, [0.56, 1.56, 0.0], atol=1e-4)

    # Twin pasak locking wedges centered symmetrically across column cheeks at (0.0, 1.30, 0.0)!
    assert np.allclose(pasak.centroid, [0.0, 1.30, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'rumah_gadang' in STREAMS
    parts = list(builder('rumah_gadang')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('stone', 'tonggak', 'rasuak', 'jariau', 'crimson', 'gold', 'teal', 'ijuk', 'silver'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    width = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    assert height > 18.5
    assert width > 36.0


def test_pasak_joint_valid_and_watertight():
    parts = list(gadang.minangkabau_pasak_baji_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_pasak_joint(parts)


@pytest.mark.parametrize('target_role', ['stone', 'tonggak', 'rasuak', 'jariau', 'pasak'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_pasak_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in gadang.minangkabau_pasak_baji_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_pasak_joint(damaged)
