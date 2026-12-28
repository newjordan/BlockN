"""Structural and precision-joinery verification for Thailand Sanctuary of Truth (Prasat Sajjatham)."""
import numpy as np
import pytest
import trimesh

from core.architecture import neon_timber_bangkok_sanctuary as truth
from core.architecture.neon_timber_monuments import STREAMS, builder


def _check_thai_teak_joint(parts):
    """Verify exact carved teak column mortises, dovetail beam_x, notched beam_z, opposing wedges & spire-post."""
    col = trimesh.util.concatenate([m for r, m in parts if r == 'column'])
    bx = trimesh.util.concatenate([m for r, m in parts if r == 'beam_x'])
    bz = trimesh.util.concatenate([m for r, m in parts if r == 'beam_z'])
    wedge = trimesh.util.concatenate([m for r, m in parts if r == 'wedge'])
    spire = trimesh.util.concatenate([m for r, m in parts if r == 'spire_post'])

    # Column top tenon seated precisely at y=2.18 inside beam_z underside mortise!
    assert abs(col.bounds[1][1] - 2.18) < 1e-4
    assert abs(col.centroid[0]) < 1e-4 and abs(col.centroid[2]) < 1e-4

    # Longitudinal dovetail beam_x passing cleanly through column through-mortise (y=[1.14, 1.66], z=[-0.09, 0.09])!
    assert abs(bx.bounds[0][0] - (-1.35)) < 1e-4 and abs(bx.bounds[1][0] - 1.35) < 1e-4
    assert abs(bx.bounds[0][1] - 1.14) < 1e-4 and abs(bx.centroid[2]) < 1e-4

    # Transverse cross-beam_z seated squarely over top tenon (y=[1.88, 2.26], z=[-1.35, 1.35])!
    assert abs(bz.bounds[0][1] - 1.88) < 1e-4 and abs(bz.bounds[1][1] - 2.26) < 1e-4
    assert abs(bz.centroid[0]) < 1e-4 and abs(bz.centroid[2]) < 1e-4

    # Twin opposing teak wedges pinning beam_x tight against column cheeks at (0.0, 1.40, 0.0)!
    assert np.allclose(wedge.centroid, [0.0, 1.40, 0.0], atol=1e-4)

    # Sculpted lotus spire-post seated cleanly on top of beam_z (y=2.26..3.08)!
    assert abs(spire.bounds[0][1] - 2.26) < 1e-4 and abs(spire.bounds[1][1] - 3.08) < 1e-4
    assert abs(spire.centroid[0]) < 1e-4 and abs(spire.centroid[2]) < 1e-4


def test_registered_and_watertight_monument():
    assert 'bangkok_sanctuary' in STREAMS
    parts = list(builder('bangkok_sanctuary')())
    assert len(parts) > 1500
    roles = {r for r, _ in parts}
    for req in ('stone', 'teak', 'teakWarm', 'teakDark', 'teakLight', 'column', 'beam_x', 'beam_z', 'roof'):
        assert req in roles
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-watertight solid in role {role}'
    all_b = np.array([m.bounds for _, m in parts])
    height = float(all_b[:, 1, 1].max() - all_b[:, 0, 1].min())
    assert height > 42.0


def test_thai_teak_joint_valid_and_watertight():
    parts = list(truth.thai_teak_dovetail_tenon_joint())
    for role, mesh in parts:
        assert mesh.is_volume, f'Non-volume joinery part: {role}'
    _check_thai_teak_joint(parts)


@pytest.mark.parametrize('target_role', ['column', 'beam_x', 'beam_z', 'wedge', 'spire_post'])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_thai_teak_joint_rejects_misaligned_member(target_role, axis):
    shift = np.zeros(3)
    shift[axis] = 0.06
    damaged = []
    for r, m in truth.thai_teak_dovetail_tenon_joint():
        mm = m.copy()
        if r == target_role:
            mm.apply_translation(shift)
        damaged.append((r, mm))
    with pytest.raises(AssertionError):
        _check_thai_teak_joint(damaged)
