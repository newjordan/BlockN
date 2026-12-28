"""Structural and precision-joinery verification for Fujian Chengqilou Four-Ring Circular Tulou Fortress."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_fujian_chengqilou as tulou
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_tulou_joint(parts):
    """Verify exact vertical column dual through-mortises, radial_beam, ring_beam, rail_post & locking pin."""
    col = trimesh.util.concatenate([m for r, m in parts if r == 'column'])
    rad = trimesh.util.concatenate([m for r, m in parts if r == 'radial_beam'])
    ring = trimesh.util.concatenate([m for r, m in parts if r == 'ring_beam'])
    rpost = trimesh.util.concatenate([m for r, m in parts if r == 'rail_post'])
    pin = trimesh.util.concatenate([m for r, m in parts if r == 'pin'])

    # Vertical gallery column centered cleanly at (0, 1.26, 0) spanning y=[0.0, 2.52]!
    assert abs(col.bounds[0][1] - 0.00) < 1e-4 and abs(col.bounds[1][1] - 2.52) < 1e-4
    assert abs(col.centroid[0]) < 1e-4 and abs(col.centroid[2]) < 1e-4

    # Radial cantilevered floor beam threading cleanly through Z-mortise at (0.0, 1.27, 0.0)!
    assert np.allclose(rad.centroid, [0.0, 1.27, 0.0], atol=1e-4)

    # Circumferential veranda ring-beam threading cleanly through X-mortise at (0.0, 1.69, 0.0)!
    assert np.allclose(ring.centroid, [0.0, 1.69, 0.0], atol=1e-4)

    # Veranda balustrade post seated strictly atop radial_beam cantilever at (0.0, 1.91, 0.98)!
    assert np.allclose(rpost.centroid, [0.0, 1.91, 0.98], atol=1e-4)

    # Hardwood locking pin centered cleanly at (0.0, 1.27, 0.24)!
    assert np.allclose(pin.centroid, [0.0, 1.27, 0.24], atol=1e-3)


def test_registered_and_watertight_monument():
    assert 'fujian_chengqilou' in STREAMS
    parts = list(builder('fujian_chengqilou')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('earth', 'column', 'radial_beam', 'ring_beam', 'firLight', 'crimson', 'tile', 'gold'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    width = float(all_b[:, 1, 0].max() - all_b[:, 0, 0].min())
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert width > 54.0
    assert height > 16.0


def test_tulou_joint_valid_and_watertight():
    parts = list(tulou.tulou_radial_gallery_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_tulou_joint(parts)


@pytest.mark.parametrize('target_role', ['column', 'radial_beam', 'ring_beam', 'rail_post', 'pin'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_tulou_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in tulou.tulou_radial_gallery_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_tulou_joint(damaged)
