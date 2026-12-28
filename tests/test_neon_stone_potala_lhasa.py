"""Structural verification and negative damage tests for Potala Palace of Lhasa."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_potala_lhasa as pl
from core.architecture.neon_stone_monuments import builder


def _red_palace_shelters_golden_stupa(parts):
    """Verify the central Red Palace rises above y=46 m with 5 gilded roofs and houses the 14 m golden Chorten Stupa."""
    stupa = [m for r, m in parts if r in ('gold_bright', 'gold_roof')
             and 21.0 <= float(m.vertices[:, 1].mean()) <= 38.0
             and abs(float(m.vertices[:, 0].mean()) - 0.5) < 4.0]
    roofs = [m for r, m in parts if r in ('gold_bright', 'gold_roof') and float(m.vertices[:, 1].min()) >= 42.0]
    return len(stupa) >= 10 and len(roofs) >= 25


def test_stupa_removal_damage():
    """Removing the enshrined Golden Chorten Stupa from the Red Palace interior must fail verification."""
    parts = list(pl.red_palace_and_golden_stupa())
    assert _red_palace_shelters_golden_stupa(parts)
    looted = [(r, m) for r, m in parts if not (r in ('gold_bright', 'gold_roof')
              and 21.0 <= float(m.vertices[:, 1].mean()) <= 38.0
              and abs(float(m.vertices[:, 0].mean()) - 0.5) < 4.0)]
    assert not _red_palace_shelters_golden_stupa(looted)


def test_potala_lhasa_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('potala_lhasa')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Tibetan stone palace count, got {total}'
    assert counts['window_black'] >= 200
    assert counts['gold_bright'] + counts['gold_roof'] >= 50
    assert counts['red_palace'] + counts['red_dark'] >= 40
    assert min_y <= -1.5 and max_y >= 53.0
