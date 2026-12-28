"""Structural verification and negative damage tests for Spiš Castle (`Spišský hrad`)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_spis as spis
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('spis')())


def _donjon_chapel_portcullis_and_bridge_intact(items) -> bool:
    """Verify Cylindrical Donjon & spiral stair, St. Elizabeth Chapel rib vaults, Gatehouse portcullis & drawbridge."""
    # 1. Romanesque Cylindrical Donjon stair treads + conical shingle cap rising above y=30m
    stair_treads = [
        m for r, m in items
        if r == 'stair'
        and hypot(m.vertices.mean(0)[0] - spis.DONJON_CX, m.vertices.mean(0)[2] - spis.DONJON_CZ) < 2.2
    ]
    if len(stair_treads) < 50:
        return False
    gold_top = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_top < spis.DONJON_TOP_Y + 8.0:
        return False

    # 2. St. Elizabeth Gothic Chapel rib vaults intact inside [CHAPEL_X0, CHAPEL_X1] x [CHAPEL_Z0, CHAPEL_Z1]
    chapel_vaults = [
        m for r, m in items
        if r == 'vault'
        and spis.CHAPEL_X0 <= m.vertices.mean(0)[0] <= spis.CHAPEL_X1
        and spis.CHAPEL_Z0 <= m.vertices.mean(0)[2] <= spis.CHAPEL_Z1
    ]
    if len(chapel_vaults) < 50:
        return False

    # 3. Zápoľský Gatehouse iron portcullis grate present at x ~ GATE_X
    iron_bars = [
        m for r, m in items
        if r == 'iron' and abs(m.vertices.mean(0)[0] - spis.GATE_X) < 3.5
    ]
    if len(iron_bars) < 8:
        return False

    # 4. East rock-cut moat timber drawbridge spans continuously from MOAT_BRIDGE_X0 to MOAT_BRIDGE_X1
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'oak' and m.vertices.mean(0)[0] > 25.5
    ]
    if len(planks) < 10:
        return False
    if min(lo[0] for lo, _ in planks) > spis.MOAT_BRIDGE_X0 + 0.4 or max(hi[0] for _, hi in planks) < spis.MOAT_BRIDGE_X1 - 0.4:
        return False

    return True


def test_spis_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'cliff', 'bedrock', 'earth', 'travertine', 'shingle', 'vault',
        'rib', 'stair', 'timber', 'oak', 'iron', 'copper', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_spis_donjon_chapel_portcullis_and_bridge():
    items = _collect_members()
    assert _donjon_chapel_portcullis_and_bridge_intact(items)


def test_spis_negative_removed_chapel_vaults_detected():
    items = _collect_members()
    assert _donjon_chapel_portcullis_and_bridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'vault'
            and spis.CHAPEL_X0 <= m.vertices.mean(0)[0] <= spis.CHAPEL_X1
            and spis.CHAPEL_Z0 <= m.vertices.mean(0)[2] <= spis.CHAPEL_Z1
        )
    ]
    assert not _donjon_chapel_portcullis_and_bridge_intact(damaged)


def test_spis_negative_severed_moat_drawbridge_detected():
    items = _collect_members()
    assert _donjon_chapel_portcullis_and_bridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'oak' and m.vertices.mean(0)[0] > 30.0)
    ]
    assert not _donjon_chapel_portcullis_and_bridge_intact(damaged)
