"""Structural verification and negative damage tests for Qutb Minar Victory Tower."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_qutb_minar_delhi as qm
from core.architecture.neon_stone_monuments import builder


def _minar_tapers_with_four_balconies(parts):
    """Verify the 72.5 m Victory Minaret tapers smoothly from R~7.4 m to R~1.5 m with projecting balconies."""
    low_r = max(float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).max())
                for r, m in parts if 2.0 <= float(m.vertices[:, 1].mean()) <= 6.0 and r != 'plaza')
    hi_r = max(float(np.hypot(m.vertices[:, 0], m.vertices[:, 2]).max())
               for r, m in parts if 67.0 <= float(m.vertices[:, 1].mean()) <= 71.5)
    balc = [m for r, m in parts if r == 'marble_white' and 27.0 <= float(m.vertices[:, 1].mean()) <= 58.0]
    return (low_r - hi_r) >= 4.5 and len(balc) >= 60


def test_minar_taper_collapse_damage():
    """Flaring the upper marble storeys of the Qutb Minar outward must fail the taper check."""
    parts = list(qm.qutb_minar_tower())
    assert _minar_tapers_with_four_balconies(parts)
    damaged = []
    for role, m in parts:
        mc = m.copy()
        if float(mc.vertices[:, 1].mean()) >= 65.0:
            mc.vertices[:, 0] *= 3.5
            mc.vertices[:, 2] *= 3.5
        damaged.append((role, mc))
    assert not _minar_tapers_with_four_balconies(damaged)


def test_qutb_minar_delhi_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('qutb_minar_delhi')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Indo-Islamic masonry count, got {total}'
    assert counts['sandstone_red'] >= 500
    assert counts['marble_white'] >= 250
    assert counts['iron_pillar'] >= 2
    assert min_y <= -1.0 and max_y >= 74.0
