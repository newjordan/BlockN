"""Structural verification and negative damage tests for the Parthenon of Athens."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_parthenon_acropolis as pt
from core.architecture.neon_stone_monuments import builder


def _octastyle_8x17_count_exact(parts):
    """Verify the outer peristyle has exact 46 Doric columns (8 fronts x 17 flanks)."""
    # Each outer Doric column yields 1 core shaft with role == 'marble' and height ~ COL_H - cap_h (~9.56 m)
    shafts = [
        m for r, m in parts
        if r == 'marble'
        and 8.8 < (float(m.vertices[:, 1].max()) - float(m.vertices[:, 1].min())) < 10.0
    ]
    return len(shafts) == 2 * pt.N_FLANK_COLS + 2 * (pt.N_FRONT_COLS - 2)


def test_peristyle_column_removal_damage():
    """Removing even a single fluted Doric column from the 8x17 peristyle must fail octastyle count."""
    parts = list(pt._octastyle_peristyle_and_entablature())
    assert _octastyle_8x17_count_exact(parts)
    damaged = list(parts)
    for idx, (r, m) in enumerate(damaged):
        if r == 'marble' and 8.8 < (float(m.vertices[:, 1].max()) - float(m.vertices[:, 1].min())) < 10.0:
            damaged.pop(idx)
            break
    assert not _octastyle_8x17_count_exact(damaged)


def test_parthenon_acropolis_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('parthenon_acropolis')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental marble member count, got {total}'
    assert counts['triglyph'] == (33 * 2 + 15 * 2) * 3  # 96 triglyphs x 3 carved vertical grooves!
    assert counts['metope'] == 32 * 2 + 14 * 2          # exact 92 classical metopes!
    assert counts['gold'] >= 6 and counts['ivory'] >= 2  # chryselephantine Athena Parthenos
    assert min_y < -2.0 and max_y > 20.5
