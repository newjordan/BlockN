"""Structural and precision-joinery verification for Lucerne Kapellbruecke & Wasserturm."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_luzern_kapellbruecke as luzern
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_trestle_joint(parts):
    """Verify exact oak pile tenon, transverse Joch cap-beam, sway brace, cogged stringer, post & purlin."""
    pile = trimesh.util.concatenate([m for r, m in parts if r == 'pile'])
    joch = trimesh.util.concatenate([m for r, m in parts if r == 'joch'])
    brace = trimesh.util.concatenate([m for r, m in parts if r == 'brace'])
    stringer = trimesh.util.concatenate([m for r, m in parts if r == 'stringer'])
    post = trimesh.util.concatenate([m for r, m in parts if r == 'post'])
    purlin = trimesh.util.concatenate([m for r, m in parts if r == 'purlin'])

    # Driven river pile top tenon seated strictly inside Joch cap-beam mortise at y=1.74!
    assert abs(pile.bounds[1][1] - 1.74) < 1e-4
    assert abs(pile.centroid[0]) < 1e-4 and abs(pile.centroid[2]) < 1e-4
    assert abs(joch.bounds[0][1] - 1.44) < 1e-4 and abs(joch.bounds[1][1] - 1.84) < 1e-4
    assert abs(joch.centroid[0]) < 1e-4 and abs(joch.centroid[2]) < 1e-4

    # Diagonal sway brace centered strictly at (0.0, 0.99, 0.65)!
    assert np.allclose(brace.centroid, [0.0, 0.99, 0.65], atol=1e-3)

    # Longitudinal deck stringer cogged squarely across Joch at y=[1.78, 2.16]!
    assert np.allclose(stringer.centroid, [0.0, 1.97, 0.0], atol=1e-4)

    # Gallery post & eaves purlin stacked strictly at y=[2.16, 3.35] & y=[3.35, 3.62]!
    assert np.allclose(post.centroid, [0.0, 2.755, 0.0], atol=1e-4)
    assert np.allclose(purlin.centroid, [0.0, 3.485, 0.0], atol=1e-4)


def test_registered_and_watertight_monument():
    assert 'luzern_kapellbruecke' in STREAMS
    parts = list(builder('luzern_kapellbruecke')())
    assert len(parts) > 1000
    roles = {r for r, _ in parts}
    for req in ('river', 'stone', 'pile', 'joch', 'stringer', 'geranium', 'paintingCream', 'tile', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    span_x = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    assert height > 32.0
    assert span_x > 54.0


def test_trestle_joint_valid_and_watertight():
    parts = list(luzern.alpine_trestle_kingpost_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_trestle_joint(parts)


@pytest.mark.parametrize('target_role', ['pile', 'joch', 'brace', 'stringer', 'post', 'purlin'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_trestle_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in luzern.alpine_trestle_kingpost_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_trestle_joint(damaged)
