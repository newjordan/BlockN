"""Structural & joinery verification tests for Swidnica Church of Peace (1657, Poland)."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_swidnica_peace as swidnica
from core.architecture.neon_timber_monuments import STREAMS, builder


def _fachwerk_node_fitted(parts):
    """Verify exact orthogonal mortise-tenon & birdsmouth seating of the Silesian Fachwerk corner."""
    post_parts = parts[:6]
    gx, gz, bx, bz = parts[6:10]
    p0, p1, p2, p3 = parts[10:14]
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Corner oak post envelope spans x,z in [-0.18, 0.18], y in [-1.60, 1.45]
    if not (np.isclose(min(m.bounds[0, 1] for m in post_parts), -1.60, atol=1e-5)
            and np.isclose(max(m.bounds[1, 1] for m in post_parts), 1.45, atol=1e-5)):
        return False

    # 2. Orthogonal girts seat into post mortises at y=[0.0, 0.30] (X) and y=[0.30, 0.60] (Z)
    if not (np.allclose(gx.bounds, [[-0.14, 0.0, -0.09], [1.85, 0.30, 0.09]], atol=1e-5)
            and np.allclose(gz.bounds, [[-0.09, 0.30, -0.14], [0.09, 0.60, 1.85]], atol=1e-5)):
        return False

    # 3. Twin diagonal K-braces rise cleanly from post faces (0.18) into girt birdsmouth pockets ([1.02, 1.38])
    if not (np.allclose(bx.bounds, [[0.18, -1.28, -0.08], [1.38, 0.10, 0.08]], atol=1e-5)
            and np.allclose(bz.bounds, [[-0.08, -0.98, 0.18], [0.08, 0.40, 1.38]], atol=1e-5)):
        return False

    # 4. Four oak draw-bore pegs lock the post-girt & girt-brace junctions at exact coordinates
    expected_pegs = [
        [0.0, 0.15, 0.0],
        [0.0, 0.45, 0.0],
        [1.20, 0.05, 0.0],
        [0.0, 0.35, 1.20],
    ]
    for peg, exp in zip((p0, p1, p2, p3), expected_pegs):
        if not np.allclose(peg.centroid, exp, atol=1e-4):
            return False

    return True


@pytest.mark.parametrize('piece', range(6, 14))
@pytest.mark.parametrize('axis', np.eye(3))
def test_swidnica_fachwerk_negative_damage(piece, axis):
    """Displacing any girt, K-brace, or oak draw-bore peg must break the Fachwerk corner fit."""
    parts = [m for _, m in swidnica.fachwerk_corner_node()]
    assert _fachwerk_node_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _fachwerk_node_fitted(parts)


def test_swidnica_baroque_timber_cathedral_structure():
    assert 'swidnica_peace' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('swidnica_peace')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 3200
    assert 27.5 <= max_y <= 30.0  # Copper baroque fleche cross height!
    # Rich exterior Fachwerk oak posts, girts & diagonal K-braces
    assert counts['post'] >= 250
    assert counts['girtX'] >= 300
    assert counts['braceX'] >= 240
    # Steep Silesian timber-shingle cross-roofs
    assert counts['shake'] + counts['shingleDark'] >= 1300
    # Baroque interior Emporen balconies, barrel vault, gilded High Altar & pipe organ
    assert counts['emporeBlue'] >= 90
    assert counts['gold'] >= 120
    assert counts['pipe'] == 25
