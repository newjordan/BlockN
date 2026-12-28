"""Structural verification and negative damage tests for Samarkand Registan Madrasa."""
from collections import Counter

import numpy as np
import pytest

from core.architecture import neon_stone_samarkand_registan as sr
from core.architecture.neon_stone_monuments import builder


def _melon_dome_is_fluted(parts, cx, cz):
    """Verify the Timurid melon dome alternates projecting turquoise flute crests and recessed cobalt grooves."""
    crest_r, groove_r = [], []
    for role, m in parts:
        ym = float(m.vertices[:, 1].mean())
        if not (21.5 < ym < 26.5):
            continue
        r_max = float(np.hypot(m.vertices[:, 0] - cx, m.vertices[:, 2] - cz).max())
        if role == 'turquoise_bright':
            crest_r.append(r_max)
        elif role == 'cobalt':
            groove_r.append(r_max)
    if not crest_r or not groove_r:
        return False
    return (np.mean(crest_r) - np.mean(groove_r)) > 0.35


def test_melon_dome_fluting_damage():
    """Flattening the melon dome flute crests inward to match the grooves must fail fluted gumbaz verification."""
    cx, cz = sr.DOME_CENTERS[0]
    parts = list(sr.fluted_melon_dome(cx, cz, 14.2, 5.2, 5.8, 10.6, n_ribs=sr.MELON_RIBS))
    assert _melon_dome_is_fluted(parts, cx, cz)
    damaged = []
    for r, m in parts:
        mc = m.copy()
        if r == 'turquoise_bright':
            mc.vertices[:, 0] = cx + (mc.vertices[:, 0] - cx) * 0.85
            mc.vertices[:, 2] = cz + (mc.vertices[:, 2] - cz) * 0.85
        damaged.append((r, mc))
    assert not _melon_dome_is_fluted(damaged, cx, cz)


def test_samarkand_registan_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('samarkand_registan')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Timurid member count, got {total}'
    assert counts['turquoise_bright'] >= 900
    assert counts['cobalt'] >= 900
    assert min_y < -1.0 and max_y > 34.0
