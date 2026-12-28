"""Structural verification and negative damage tests for the Great Apadana of Persepolis."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_persepolis_apadana as pp
from core.architecture.neon_stone_monuments import builder


def _bull_capitals_cradle_cedar_beams(parts):
    """Verify the 72 Achaemenid double bull-protome capitals sit directly under the cedar roof girders at y~23.4 m."""
    bulls = [m for r, m in parts if r == 'bull_stone']
    beams = [m for r, m in parts if r == 'cedar_beam']
    if len(bulls) < 200 or len(beams) < 10:
        return False
    bull_top = max(float(m.vertices[:, 1].max()) for m in bulls)
    beam_bot = min(float(m.vertices[:, 1].min()) for m in beams)
    return abs(bull_top - pp.ROOF_Y) < 0.25 and beam_bot < bull_top


def test_capital_detachment_damage():
    """Lifting the cedar roof beams clear above the bull-protome capital saddles must fail structural verification."""
    parts = list(pp.apadana_columns_and_hall())
    assert _bull_capitals_cradle_cedar_beams(parts)
    lifted = []
    for role, m in parts:
        mc = m.copy()
        if role == 'cedar_beam':
            mc.vertices[:, 1] += 2.5
        lifted.append((role, mc))
    assert not _bull_capitals_cradle_cedar_beams(lifted)


def test_persepolis_apadana_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('persepolis_apadana')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Persian stone count, got {total}'
    assert counts['bull_stone'] >= 200
    assert counts['cedar_beam'] >= 10
    assert counts['relief_stone'] >= 2
    assert min_y <= -1.0 and max_y >= 25.5
