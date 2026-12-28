"""Structural verification and negative damage tests for the Temple of Bacchus at Baalbek."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_baalbek_bacchus as bb
from core.architecture.neon_stone_monuments import builder


def _peristyle_has_recessed_coffers(parts):
    """Verify the peristyle ambulatory ceiling has coffer ribs projecting below recessed coffer lids."""
    rib_ymin = [float(m.vertices[:, 1].min()) for r, m in parts if r == 'coffer_rib']
    lid_ymin = [float(m.vertices[:, 1].min()) for r, m in parts if r == 'coffer_recess']
    if len(rib_ymin) < 80 or len(lid_ymin) < 25:
        return False
    return (float(np.mean(lid_ymin)) - float(np.mean(rib_ymin))) >= 0.50


def test_coffer_flattening_damage():
    """Flattening the deeply recessed peristyle stone coffers flush with the ribs must fail verification."""
    parts = list(bb.peristyle_and_coffered_ceiling())
    assert _peristyle_has_recessed_coffers(parts)
    flattened = []
    for role, m in parts:
        mc = m.copy()
        if role == 'coffer_recess':
            mc.vertices[:, 1] -= 0.70
        flattened.append((role, mc))
    assert not _peristyle_has_recessed_coffers(flattened)


def test_baalbek_bacchus_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('baalbek_bacchus')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Roman limestone count, got {total}'
    assert counts['coffer_rib'] >= 80
    assert counts['trilithon'] >= 2
    assert counts['roof_tile'] + counts['roof_tile_dark'] >= 100
    assert min_y <= -1.0 and max_y >= 32.0
