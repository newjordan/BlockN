"""Structural verification and negative damage tests for Great Stupa of Sanchi."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_sanchi_great_stupa as sc
from core.architecture.neon_stone_monuments import builder


def _torana_architraves_bow_upward(parts):
    """Verify Sanchi Torana triple architraves bow smoothly upward at center relative to their volute ends."""
    # Inspect the topmost architrave band (y in 8.8..10.3)
    arch_blocks = [
        m for r, m in parts
        if r in ('carving', 'sandstone_light')
        and 8.8 < float(m.vertices[:, 1].mean()) < 10.2
        and abs(float(m.vertices[:, 2].mean()) - (-27.2)) < 0.6
    ]
    if len(arch_blocks) < 10:
        return False
    center_y = max(float(m.vertices[:, 1].mean()) for m in arch_blocks if abs(float(m.vertices[:, 0].mean())) < 1.0)
    end_y = min(float(m.vertices[:, 1].mean()) for m in arch_blocks if abs(float(m.vertices[:, 0].mean())) > 3.5)
    return center_y > end_y + 0.35


def test_torana_architrave_sag_damage():
    """Flattening or sagging the curved Torana architrave center downward must fail upward-bow verification."""
    parts = list(sc.torana_gateway(0.0, -27.2, 0.0))
    assert _torana_architraves_bow_upward(parts)
    damaged = []
    for r, m in parts:
        mc = m.copy()
        if abs(float(mc.vertices[:, 0].mean())) < 1.2 and 8.8 < float(mc.vertices[:, 1].mean()) < 10.2:
            mc.vertices[:, 1] -= 0.75
        damaged.append((r, mc))
    assert not _torana_architraves_bow_upward(damaged)


def test_sanchi_great_stupa_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('sanchi_great_stupa')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Sanchi masonry count, got {total}'
    assert counts['vedika'] >= 150
    assert counts['anda'] + counts['anda_warm'] >= 350
    assert counts['gold'] >= 25  # 4 Dharmachakra wheels + golden relic casket + chattra finial
    assert min_y < -1.0 and max_y > 25.0
