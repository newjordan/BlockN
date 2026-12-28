"""Structural verification and negative damage tests for the Great Pyramid of Giza."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_giza_khufu_pyramid as gz
from core.architecture.neon_stone_monuments import builder


def _kings_chamber_has_five_relieving_tiers(parts):
    """Verify the Aswan red-granite King's Chamber carries 5 stacked stress-relieving beam tiers below gable roof."""
    beams = [m for r, m in parts if r in ('aswan_granite', 'aswan_granite_light')
             and 18.0 <= float(m.vertices[:, 1].mean()) <= 23.0
             and 7.2 <= float(m.vertices[:, 2].mean()) <= 13.8]
    if len(beams) < 25:
        return False
    # Check distinct vertical relieving beam elevations (5 stacked tiers!)
    ys = sorted({round(float(m.vertices[:, 1].min()), 1) for m in beams})
    return len(ys) >= 5


def test_relieving_chambers_collapse_damage():
    """Collapsing the five stacked Aswan granite stress-relieving chambers must fail engineering verification."""
    parts = list(gz.khufu_pyramid_shell_and_chambers())
    assert _kings_chamber_has_five_relieving_tiers(parts)
    collapsed = [(r, m) for r, m in parts if not (r in ('aswan_granite', 'aswan_granite_light')
                 and float(m.vertices[:, 1].mean()) >= 19.0)]
    assert not _kings_chamber_has_five_relieving_tiers(collapsed)


def test_giza_khufu_pyramid_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('giza_khufu_pyramid')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Khufu masonry count, got {total}'
    assert counts['aswan_granite'] + counts['aswan_granite_light'] >= 40
    assert counts['tura_white'] + counts['tura_cream'] >= 200
    assert counts['electrum_gold'] >= 1
    assert min_y <= -4.5 and max_y >= 40.5
