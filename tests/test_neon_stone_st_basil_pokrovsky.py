"""Structural verification and negative damage tests for Saint Basil's Cathedral."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_st_basil_pokrovsky as sb
from core.architecture.neon_stone_monuments import builder


def _shatyor_is_hollow_spire(parts):
    """Verify the central octagonal brick shatyor spire tapers upward while remaining hollow inside (r > 1.2 m)."""
    spire_r_low, spire_r_hi = [], []
    core_blocked = False
    for role, m in parts:
        ym = float(m.vertices[:, 1].mean())
        rm = float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).mean())
        if 30.0 <= ym <= 32.0:
            spire_r_low.append(rm)
            if rm < 1.2:
                core_blocked = True
        elif 39.5 <= ym <= 41.5:
            spire_r_hi.append(rm)
    if core_blocked or not spire_r_low or not spire_r_hi:
        return False
    return float(np.mean(spire_r_low)) > float(np.mean(spire_r_hi)) + 1.8


def test_shatyor_hollow_and_taper_damage():
    """Plugging the hollow central shatyor vault core must fail the hollow-spire structural check."""
    parts = list(sb.central_shatyor_tower())
    assert _shatyor_is_hollow_spire(parts)
    from core.architecture.neon_stone_monuments import cylinder_y
    plugged = parts + [('brick_red', cylinder_y(0.9, 30.0, 32.0, 0.0, 0.0, sections=10))]
    assert not _shatyor_is_hollow_spire(plugged)


def test_st_basil_pokrovsky_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('st_basil_pokrovsky')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental brick/stone count, got {total}'
    assert counts['tile_green'] >= 200
    assert counts['dome_cobalt'] >= 80
    assert counts['dome_crimson'] >= 80
    assert counts['white_stone'] >= 250
    assert min_y <= -1.0 and max_y >= 47.0
