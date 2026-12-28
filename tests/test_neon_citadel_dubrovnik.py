"""Structural verification and negative damage tests for Dubrovnik Citadel."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_dubrovnik as dub
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('dubrovnik')())


def _minceta_bokar_and_pile_bridge_intact(items) -> bool:
    """Verify Fort Minčeta crown + stair, Fort Bokar sea bastion, Onofrio Fountain & Pile Gate bridge."""
    # 1. Fort Minčeta cantilevered machicolated crown + upper watch turret banner
    minceta_corbels = [
        m for r, m in items
        if r == 'corbel'
        and hypot(m.vertices.mean(0)[0] - dub.MINCETA_CX, m.vertices.mean(0)[2] - dub.MINCETA_CZ) < 11.5
        and m.vertices.mean(0)[1] > dub.MINCETA_DECK_Y - 1.5
    ]
    if len(minceta_corbels) < 60:
        return False

    # 2. Fort Minčeta interior helical stone staircase rising through casemate tiers
    stair_treads = [
        m for r, m in items
        if r == 'stair'
        and hypot(m.vertices.mean(0)[0] - dub.MINCETA_CX, m.vertices.mean(0)[2] - dub.MINCETA_CZ) < 3.0
    ]
    if len(stair_treads) < 60:
        return False

    # 3. Fort Bokar sea bastion rooted below sea level (y < -3.0) and crowned above y = 13.0
    bokar_stones = [
        m for r, m in items
        if r == 'limestone'
        and hypot(m.vertices.mean(0)[0] - dub.BOKAR_CX, m.vertices.mean(0)[2] - dub.BOKAR_CZ) < 9.0
    ]
    if not bokar_stones:
        return False
    if min(m.vertices[:, 1].min() for m in bokar_stones) > -3.0:
        return False
    if max(m.vertices[:, 1].max() for m in bokar_stones) < dub.BOKAR_DECK_Y + 1.5:
        return False

    # 4. Pile Gate drawbridge continuously spans the dry moat gap (-17.4 .. -13.2)
    draw_planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'oak' and abs(m.vertices.mean(0)[2] - dub.PILE_Z) < 2.2
    ]
    if len(draw_planks) < 10:
        return False
    if min(lo[0] for lo, _ in draw_planks) > -17.0 or max(hi[0] for _, hi in draw_planks) < -13.5:
        return False

    # 5. Onofrio's Great Fountain terracotta dome crown intact
    dome_tiles = [
        m for r, m in items
        if r == 'terracotta'
        and hypot(m.vertices.mean(0)[0] - dub.ONOFRIO_CX, m.vertices.mean(0)[2] - dub.ONOFRIO_CZ) < dub.ONOFRIO_R + 0.5
        and m.vertices.mean(0)[1] > 4.0
    ]
    if len(dome_tiles) < 80:
        return False

    return True


def test_dubrovnik_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'water', 'cliff', 'limestone', 'terracotta', 'corbel', 'voussoir',
        'vault', 'rib', 'stair', 'oak', 'iron', 'bronze', 'copper', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_dubrovnik_minceta_bokar_pile_and_onofrio():
    items = _collect_members()
    assert _minceta_bokar_and_pile_bridge_intact(items)


def test_dubrovnik_negative_severed_pile_drawbridge_detected():
    items = _collect_members()
    assert _minceta_bokar_and_pile_bridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'oak' and abs(m.vertices.mean(0)[2] - dub.PILE_Z) < 2.2 and m.vertices.mean(0)[0] < -15.5)
    ]
    assert not _minceta_bokar_and_pile_bridge_intact(damaged)


def test_dubrovnik_negative_removed_minceta_machicolations_detected():
    items = _collect_members()
    assert _minceta_bokar_and_pile_bridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'corbel'
            and hypot(m.vertices.mean(0)[0] - dub.MINCETA_CX, m.vertices.mean(0)[2] - dub.MINCETA_CZ) < 11.5
            and m.vertices.mean(0)[1] > dub.MINCETA_DECK_Y - 1.5
        )
    ]
    assert not _minceta_bokar_and_pile_bridge_intact(damaged)
