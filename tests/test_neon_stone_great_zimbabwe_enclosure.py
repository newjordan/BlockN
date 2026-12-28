"""Structural verification and negative damage tests for Great Zimbabwe Great Enclosure."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_great_zimbabwe_enclosure as gz
from core.architecture.neon_stone_monuments import builder


def _conical_tower_tapers_upward(parts):
    """Verify the 10.6 m granite Conical Tower tapers monotonically from base R~3.05 m to crown R~1.55 m."""
    tower = [
        m for r, m in parts
        if np.hypot(m.vertices[:, 0].mean() - gz.CONICAL_CX, m.vertices[:, 2].mean() - gz.CONICAL_CZ) < 3.4
        and float(m.vertices[:, 1].max()) <= gz.CONICAL_H + 0.1
    ]
    if len(tower) < 200:
        return False
    low_r = max(float(np.hypot(m.vertices[:, 0] - gz.CONICAL_CX, m.vertices[:, 2] - gz.CONICAL_CZ).max())
                for m in tower if float(m.vertices[:, 1].mean()) < 2.0)
    hi_r = max(float(np.hypot(m.vertices[:, 0] - gz.CONICAL_CX, m.vertices[:, 2] - gz.CONICAL_CZ).max())
               for m in tower if float(m.vertices[:, 1].mean()) > 8.5)
    return low_r > hi_r + 1.0


def test_conical_tower_flare_damage():
    """Flaring the crown of the Conical Tower outward past its base must fail conical taper check."""
    parts = list(gz.conical_tower_and_parallel_passage())
    assert _conical_tower_tapers_upward(parts)
    damaged = []
    for r, m in parts:
        mc = m.copy()
        if float(mc.vertices[:, 1].mean()) > 8.5:
            mc.vertices[:, 0] = gz.CONICAL_CX + (mc.vertices[:, 0] - gz.CONICAL_CX) * 2.5
            mc.vertices[:, 2] = gz.CONICAL_CZ + (mc.vertices[:, 2] - gz.CONICAL_CZ) * 2.5
        damaged.append((r, mc))
    assert not _conical_tower_tapers_upward(damaged)


def test_great_zimbabwe_enclosure_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('great_zimbabwe_enclosure')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental dry-stone granite count, got {total}'
    assert counts['chevron_light'] >= 25
    assert counts['monolith'] >= 6
    assert counts['soapstone'] >= 2
    assert min_y < -1.0 and max_y > 12.0
