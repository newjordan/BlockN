"""Structural verification and negative damage tests for the Great Mosque of Djenne."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_djenne_sudano as dj
from core.architecture.neon_stone_monuments import builder


def _qibla_minarets_have_ostrich_eggs_and_torons(parts):
    """Verify the 3 Qibla minaret towers carry ostrich-egg finials above y=20 m and bristling toron beams."""
    eggs = [m for r, m in parts if r == 'ostrich_egg']
    torons = [m for r, m in parts if r == 'toron_wood']
    if len(eggs) < 6 or len(torons) < 100:
        return False
    max_egg_y = max(float(m.vertices[:, 1].max()) for m in eggs)
    # Check torons actually project proud of the Qibla east wall (x > 34.8)
    protruding = sum(1 for m in torons if float(m.vertices[:, 0].max()) > 34.8)
    return max_egg_y >= 24.0 and protruding >= 80


def test_toron_stripping_damage():
    """Stripping the projecting palm-wood toron tie-beams from the Qibla towers must fail verification."""
    parts = list(dj.qibla_facade_and_minarets())
    assert _qibla_minarets_have_ostrich_eggs_and_torons(parts)
    stripped = [(r, m) for r, m in parts if r != 'toron_wood']
    assert not _qibla_minarets_have_ostrich_eggs_and_torons(stripped)


def test_djenne_sudano_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('djenne_sudano')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Sudano-Sahelian count, got {total}'
    assert counts['toron_wood'] >= 200
    assert counts['terracotta_vent'] >= 20
    assert counts['ostrich_egg'] >= 6
    assert min_y <= -0.5 and max_y >= 24.0
