"""Structural & joinery verification tests for Westminster Hall 20m Oak Hammerbeam Great Hall."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_westminster_hall as hall
from core.architecture.neon_timber_monuments import STREAMS, builder


def _junction_fitted(parts):
    """Verify exact mortise-tenon seating & draw-bore peg locking of the hammerbeam junction."""
    hammer, hpost, brace, arch_l, arch_r, *pegs = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Hammerbeam horizontal envelope & mortise depths
    if not (np.allclose(hammer.bounds[:, 0], [4.90, 8.20], atol=1e-5)
            and np.allclose(hammer.bounds[:, 1], [11.95, 12.60], atol=1e-5)
            and np.allclose(hammer.bounds[:, 2], [-0.30, 0.30], atol=1e-5)):
        return False

    # 2. Hammer-post bottom tenon seats exactly into upper mortise floor y=12.36 inside x=[5.95, 6.45]
    if not (np.allclose(hpost.bounds[:, 0], [5.88, 6.52], atol=1e-5)
            and np.allclose(hpost.bounds[:, 1], [12.36, 15.20], atol=1e-5)
            and np.allclose(hpost.bounds[:, 2], [-0.22, 0.22], atol=1e-5)):
        return False
    tenon_verts = hpost.vertices[np.isclose(hpost.vertices[:, 1], 12.36, atol=1e-5)]
    if not np.allclose([tenon_verts[:, 0].min(), tenon_verts[:, 0].max()], [5.95, 6.45], atol=1e-5):
        return False

    # 3. Curved lower brace tenon seats cleanly up to y=12.18 inside lower mortise x=[6.35, 6.85]
    if not (np.allclose(brace.bounds[:, 0], [6.35, 8.35], atol=1e-5)
            and np.allclose(brace.bounds[:, 1], [9.95, 12.18], atol=1e-5)
            and np.allclose(brace.bounds[:, 2], [-0.18, 0.18], atol=1e-5)):
        return False
    br_top = brace.vertices[np.isclose(brace.vertices[:, 1], 12.18, atol=1e-5)]
    if not np.allclose([br_top[:, 0].min(), br_top[:, 0].max()], [6.35, 6.85], atol=1e-5):
        return False

    # 4. Twin laminated Great Arch Rib cheeks flush against +/- Z sides of hammerbeam (z=+/-0.30..+/-0.46)
    if not (np.allclose(arch_l.bounds[:, 2], [-0.46, -0.30], atol=1e-5)
            and np.allclose(arch_r.bounds[:, 2], [0.30, 0.46], atol=1e-5)
            and np.allclose(arch_l.bounds[:, :2], arch_r.bounds[:, :2], atol=1e-5)
            and np.allclose(arch_l.bounds[:, 0], [4.95, 8.32], atol=1e-5)
            and np.allclose(arch_l.bounds[:, 1], [10.55, 14.75], atol=1e-5)):
        return False

    # 5. Four oak draw-bore pegs pass cleanly through both cheeks & tenons at exact centers
    expected_pegs = [
        [6.10, 12.48, 0.0],
        [6.30, 12.48, 0.0],
        [6.50, 12.06, 0.0],
        [6.70, 12.06, 0.0],
    ]
    if len(pegs) != 4:
        return False
    for p, exp in zip(pegs, expected_pegs):
        if not np.allclose(p.centroid, exp, atol=1e-4):
            return False

    return True


@pytest.mark.parametrize('piece', range(9))
@pytest.mark.parametrize('axis', np.eye(3))
def test_westminster_hammerbeam_negative_damage(piece, axis):
    """Displacing any oak member or peg in the hammerbeam junction must break the fit."""
    parts = [m for _, m in hall.hammerbeam_junction()]
    assert _junction_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _junction_fitted(parts)


def test_westminster_hall_20m_span_and_structure():
    assert 'westminster_hall' in STREAMS
    assert 2.0 * hall.HALF_SPAN >= 20.0
    assert len(hall.TRUSS_ZS) == 13

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('westminster_hall')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 3500
    assert 34.5 <= max_y <= 36.5  # Smoke-lantern flèche finial height
    # 13 trusses -> 13 collar beams, 26 hammerbeams, 26 hammerposts, 26 carved shields
    assert counts['collar'] == 13
    assert counts['hammer'] >= 26
    assert counts['hammerpost'] == 26
    assert counts['shield'] == 26
    assert counts['greatarch'] == 13 * 2 * 16
    assert counts['windbrace'] == 12 * 2 * 2 * 2
    assert counts['louvre'] == 8 * 9
