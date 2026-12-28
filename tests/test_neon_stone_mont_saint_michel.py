"""Structural verification and negative damage tests for Mont-Saint-Michel Abbey Mount."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_mont_saint_michel as msm
from core.architecture.neon_stone_monuments import builder


def _spire_rises_continuously_above_abbey(parts):
    """Verify the crossing tower & needle spire taper continuously up to the Archangel statue (>68 m)."""
    spire_r = []
    max_gold_y = -np.inf
    for role, m in parts:
        ym = float(m.vertices[:, 1].mean())
        if role == 'gold_bright':
            max_gold_y = max(max_gold_y, float(m.vertices[:, 1].max()))
        if role in ('spire_slate', 'slate_dark') and ym >= 53.5:
            rm = float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).max())
            spire_r.append((ym, rm))
    if len(spire_r) < 10 or max_gold_y < 68.0:
        return False
    spire_r.sort()
    return spire_r[0][1] > spire_r[-1][1] + 2.0


def test_spire_truncation_damage():
    """Truncating the upper spire & Archangel statue must fail the spire height & taper check."""
    parts = list(msm.abbey_church_and_archangel_spire())
    assert _spire_rises_continuously_above_abbey(parts)
    truncated = [(r, m) for r, m in parts if float(m.vertices[:, 1].max()) < 62.0]
    assert not _spire_rises_continuously_above_abbey(truncated)


def test_mont_saint_michel_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('mont_saint_michel')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Normandy granite count, got {total}'
    assert counts['granite_light'] >= 400
    assert counts['slate_roof'] + counts['slate_dark'] + counts['spire_slate'] >= 100
    assert counts['gold_bright'] >= 4
    assert min_y <= -1.5 and max_y >= 68.0
