"""Structural and precision-joinery verification for Strasbourg Maison Kammerzell Guildhouse."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_kammerzell_guildhouse as kammerzell
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_jetty_joint(parts):
    """Verify exact post tenon, wall-plate, sculpted corbel, cantilevered joist, bressummer, upper post & brace."""
    post = trimesh.util.concatenate([m for r, m in parts if r == 'post'])
    plate = trimesh.util.concatenate([m for r, m in parts if r == 'plate'])
    corbel = trimesh.util.concatenate([m for r, m in parts if r == 'corbel'])
    joist = trimesh.util.concatenate([m for r, m in parts if r == 'joist'])
    bress = trimesh.util.concatenate([m for r, m in parts if r == 'bressummer'])
    upost = trimesh.util.concatenate([m for r, m in parts if r == 'upper_post'])
    brace = trimesh.util.concatenate([m for r, m in parts if r == 'brace'])

    # Lower post tenon seated precisely inside wall-plate underside mortise at y=1.98!
    assert abs(post.bounds[1][1] - 1.98) < 1e-4
    assert abs(post.centroid[0]) < 1e-4 and abs(post.centroid[2]) < 1e-4
    assert abs(plate.bounds[0][1] - 1.70) < 1e-4 and abs(plate.bounds[1][1] - 2.06) < 1e-4
    assert abs(plate.centroid[0]) < 1e-4 and abs(plate.centroid[2]) < 1e-4

    # Carved oak corbel seated flush against post front (z=-0.16) and under overhanging joist (y=2.06)!
    assert abs(corbel.bounds[1][2] - (-0.16)) < 1e-4 and abs(corbel.bounds[1][1] - 2.06) < 1e-4
    assert abs(corbel.centroid[0]) < 1e-4

    # Cantilevered floor joist bearing squarely on plate (y=2.06) and projecting out to z=-1.06!
    assert abs(joist.bounds[0][1] - 2.06) < 1e-4 and abs(joist.bounds[0][2] - (-1.06)) < 1e-4
    assert abs(joist.centroid[0]) < 1e-4

    # Overhanging bressummer sill seated in joist top notch (z=[-0.98, -0.66], y=[2.30, 2.66])!
    assert np.allclose(bress.centroid, [0.0, 2.48, -0.82], atol=1e-4)

    # Jettied upper-story corner post & Alsatian diagonal brace aligned cleanly on z=-0.82!
    assert np.allclose(upost.centroid, [0.0, 3.155, -0.82], atol=1e-4)
    assert np.allclose(brace.centroid, [0.545, 3.135, -0.82], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'kammerzell_guildhouse' in STREAMS
    parts = list(builder('kammerzell_guildhouse')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('sandstone', 'plaster', 'post', 'corbel', 'joist', 'bressummer', 'brace', 'glass', 'copper', 'tile', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert height > 25.0


def test_jetty_joint_valid_and_watertight():
    parts = list(kammerzell.alsatian_jetty_dragon_beam_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_jetty_joint(parts)


@pytest.mark.parametrize('target_role', ['post', 'plate', 'corbel', 'joist', 'bressummer', 'upper_post', 'brace'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_jetty_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in kammerzell.alsatian_jetty_dragon_beam_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_jetty_joint(damaged)
