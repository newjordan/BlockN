"""Structural verification and negative damage tests for Palmyra Temple of Bel & Tetrapylon."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_palmyra_bel as pb
from core.architecture.neon_stone_monuments import builder


def _tetrapylon_has_four_clustered_pavilions(parts):
    """Verify the Palmyra Tetrapylon consists of 4 symmetric corner pavilions with 16 pink-granite columns."""
    pink = [m for r, m in parts if r == 'granite_pink']
    if len(pink) < 30:
        return False
    quads = set()
    for m in pink:
        sx = 1 if float(m.vertices[:, 0].mean()) > -36.0 else -1
        sz = 1 if float(m.vertices[:, 2].mean()) > 0.0 else -1
        quads.add((sx, sz))
    return len(quads) == 4


def test_tetrapylon_corner_collapse_damage():
    """Removing one corner 4-column pavilion from the Tetrapylon must fail the 4-pier symmetry check."""
    parts = list(pb.monumental_tetrapylon())
    assert _tetrapylon_has_four_clustered_pavilions(parts)
    collapsed = [(r, m) for r, m in parts if not (float(m.vertices[:, 0].mean()) > -36.0 and float(m.vertices[:, 2].mean()) > 0.0)]
    assert not _tetrapylon_has_four_clustered_pavilions(collapsed)


def test_palmyra_bel_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('palmyra_bel')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Palmyrene masonry count, got {total}'
    assert counts['granite_pink'] >= 30
    assert counts['palmyra_light'] >= 500
    assert min_y <= -1.0 and max_y >= 22.0
