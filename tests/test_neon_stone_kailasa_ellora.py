"""Structural verification and negative damage tests for Kailasa Temple at Ellora."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_kailasa_ellora as ke
from core.architecture.neon_stone_monuments import builder


def _vimana_sanctuary_hollow(parts):
    """Verify the Garbhagriha inner sanctuary inside the main Dravidian Vimana has open space around the Lingam."""
    # Check an open circumambulation zone inside cella: x in (15.6, 16.8), z in (-1.0, 1.0), y in (9.0, 12.2)
    lo = np.array([ke.VIMANA_CX + 1.4, ke.PLINTH_TOP_Y + 1.5, -1.0])
    hi = np.array([ke.VIMANA_CX + 2.4, ke.PLINTH_TOP_Y + 4.5, 1.0])
    for _, m in parts:
        mlo, mhi = m.vertices.min(axis=0), m.vertices.max(axis=0)
        if (np.minimum(mhi, hi) - np.maximum(mlo, lo) > 1e-3).all():
            return False
    return True


def test_garbhagriha_solid_plug_damage():
    """Plugging the hollow Garbhagriha sanctuary with solid basalt must fail sanctuary void check."""
    parts = list(ke.dravidian_vimana_tower(ke.VIMANA_CX, 0.0, ke.PLINTH_TOP_Y, 6.2, n_tiers=4, hollow=True))
    assert _vimana_sanctuary_hollow(parts)
    solid_parts = list(ke.dravidian_vimana_tower(ke.VIMANA_CX, 0.0, ke.PLINTH_TOP_Y, 6.2, n_tiers=4, hollow=False))
    assert not _vimana_sanctuary_hollow(solid_parts)


def test_kailasa_ellora_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('kailasa_ellora')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental monolithic basalt count, got {total}'
    assert counts['carving'] >= 300
    assert counts['gold'] >= 10
    assert min_y < -1.0 and max_y > 31.0
