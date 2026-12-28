"""Structural and precision-joinery verification for Bhutan Punakha Bazham Bridge & Gatehouses."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_punakha_bazham as bazham
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_bazham_joint(parts):
    """Verify exact 3-tier cantilever log step, oak binder seats, post tenon, winged zhu bracket & purlin."""
    ca = trimesh.util.concatenate([m for r, m in parts if r == 'cantilever_a'])
    cb = trimesh.util.concatenate([m for r, m in parts if r == 'cantilever_b'])
    cc = trimesh.util.concatenate([m for r, m in parts if r == 'cantilever_c'])
    binder = trimesh.util.concatenate([m for r, m in parts if r == 'binder'])
    post = trimesh.util.concatenate([m for r, m in parts if r == 'post'])
    zhu = trimesh.util.concatenate([m for r, m in parts if r == 'zhu'])
    purlin = trimesh.util.concatenate([m for r, m in parts if r == 'purlin'])

    # 3 stepped pine cantilever tiers progressing +0.45m each along +X with 0.12m vertical binder pockets!
    assert np.allclose(ca.centroid, [-0.45, 0.12, 0.0], atol=1e-4)
    assert np.allclose(cb.centroid, [-0.225, 0.48, 0.0], atol=1e-4)
    assert np.allclose(cc.centroid, [0.0, 0.84, 0.0], atol=1e-4)

    # Transverse oak spacer-binders seated strictly between tiers (0.24..0.36 & 0.60..0.72)
    assert np.allclose(binder.centroid, [0.415, 0.48, 0.0], atol=1e-4)

    # Gallery column seated on cantilever_c (y=0.96) with top tenon at y=2.18 inside winged zhu mortise!
    assert abs(post.bounds[0][1] - 0.96) < 1e-4 and abs(post.bounds[1][1] - 2.18) < 1e-4
    assert abs(post.centroid[0]) < 1e-4 and abs(post.centroid[2]) < 1e-4
    assert abs(zhu.bounds[0][1] - 1.92) < 1e-4 and abs(zhu.bounds[1][1] - 2.26) < 1e-4
    assert abs(zhu.centroid[0]) < 1e-4 and abs(zhu.centroid[2]) < 1e-4

    # Longitudinal gallery purlin seated squarely on top of zhu bracket at y=2.26..2.54!
    assert np.allclose(purlin.centroid, [0.0, 2.40, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'punakha_bazham' in STREAMS
    parts = list(builder('punakha_bazham')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('river', 'whitewash', 'kemar', 'crimson', 'cantilever_a', 'cantilever_b', 'cantilever_c', 'binder', 'zhu', 'shingle', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    span_x = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    assert height > 18.5
    assert span_x > 50.0


def test_bazham_joint_valid_and_watertight():
    parts = list(bazham.bhutan_bazham_cantilever_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_bazham_joint(parts)


@pytest.mark.parametrize('target_role', ['cantilever_a', 'cantilever_b', 'cantilever_c', 'binder', 'post', 'zhu', 'purlin'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_bazham_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in bazham.bhutan_bazham_cantilever_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_bazham_joint(damaged)
