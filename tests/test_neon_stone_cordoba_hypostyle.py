"""Structural verification and negative damage tests for Great Mosque of Cordoba."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_cordoba_hypostyle as cb
from core.architecture.neon_stone_monuments import builder


def _horseshoe_extends_below_center(parts, cy):
    """Verify authentic Umayyad horseshoe voussoirs sweep past the 180-deg equator below cy."""
    v = [m for r, m in parts if r in ('ablaq_red', 'ablaq_white')]
    if len(v) < 11:
        return False
    min_y = min(float(m.vertices[:, 1].min()) for m in v)
    return min_y < cy - 0.35


def test_horseshoe_arch_pinch_damage():
    """Truncating a horseshoe arch to a plain semicircle must fail the Umayyad horseshoe check."""
    hs = list(cb.ablaq_horseshoe_arch(0.0, 4.68, 0.0, 1.92, 2.52, 0.56, 13, axis='x', horseshoe=True))
    assert _horseshoe_extends_below_center(hs, 4.68)
    semi = list(cb.ablaq_horseshoe_arch(0.0, 4.68, 0.0, 1.92, 2.52, 0.56, 13, axis='x', horseshoe=False))
    assert not _horseshoe_extends_below_center(semi, 4.68)


def test_cordoba_hypostyle_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('cordoba_hypostyle')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental hypostyle member count, got {total}'
    # 8 arcades x 7 bays x (13 horseshoe + 11 semicircular) = 1344+ alternating red/white ablaq voussoirs!
    assert counts['ablaq_red'] >= 650 and counts['ablaq_white'] >= 650
    assert counts['vault_rib'] >= 80  # Al-Hakam II 8-rib intersecting star vault
    assert min_y < -1.0 and max_y > 31.0
