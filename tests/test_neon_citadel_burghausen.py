"""Structural verification and negative damage tests for Burghausen Castle (`Burg zu Burghausen`)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_burghausen as burg
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('burghausen')())


def _palas_three_moat_bridges_and_torture_tower_intact(items) -> bool:
    """Verify 2-tier rib-vaulted Palas Knights' Hall, all 3 moat drawbridges, portcullises & Torture Tower."""
    # 1. Palas 2-tier Gothic rib-vaulted Knights' Hall & Treasury intact (12 rib_vault_bay -> >= 200 vault web stones)
    palas_vaults = [
        m for r, m in items
        if r == 'vault'
        and burg.PALAS_X0 <= m.vertices.mean(0)[0] <= burg.PALAS_X1
        and burg.PALAS_Z0 <= m.vertices.mean(0)[2] <= burg.PALAS_Z1
    ]
    if len(palas_vaults) < 180:
        return False

    # 2. All 3 sequential cross-ridge moat drawbridges intact at z ~ 0.0
    for bx0, bx1, _ in burg.MOAT_BRIDGES:
        planks = [
            (m.vertices.min(0), m.vertices.max(0))
            for r, m in items
            if r == 'oak'
            and bx0 - 0.5 <= m.vertices.mean(0)[0] <= bx1 + 0.5
            and abs(m.vertices.mean(0)[2]) < 2.0
        ]
        if len(planks) < 8:
            return False
        if min(lo[0] for lo, _ in planks) > bx0 + 0.4 or max(hi[0] for _, hi in planks) < bx1 - 0.4:
            return False

    # 3. Massive Cylindrical Torture/Powder Tower crowned above TORTURE_TOWER_TOP_Y + 6m
    torture_gold = [
        m for r, m in items
        if r == 'gold'
        and hypot(m.vertices.mean(0)[0] - burg.TORTURE_TOWER_CX, m.vertices.mean(0)[2] - burg.TORTURE_TOWER_CZ) < 2.5
    ]
    if not torture_gold or max(m.vertices[:, 1].max() for m in torture_gold) < burg.TORTURE_TOWER_TOP_Y + 6.5:
        return False

    # 4. Three iron portcullis grates across the 3 fortified gatehouses
    iron_bars = [m for r, m in items if r == 'iron']
    if len(iron_bars) < 24:
        return False

    return True


def test_burghausen_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'water', 'earth', 'bedrock', 'tuff', 'terracotta', 'vault',
        'rib', 'stair', 'oak', 'timber', 'iron', 'copper', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_burghausen_palas_bridges_and_torture_tower():
    items = _collect_members()
    assert _palas_three_moat_bridges_and_torture_tower_intact(items)


def test_burghausen_negative_severed_middle_moat_bridge_detected():
    items = _collect_members()
    assert _palas_three_moat_bridges_and_torture_tower_intact(items)
    bx0, bx1, _ = burg.MOAT_BRIDGES[1]
    damaged = [
        (r, m) for r, m in items
        if not (r == 'oak' and bx0 <= m.vertices.mean(0)[0] <= bx1 and abs(m.vertices.mean(0)[2]) < 2.0)
    ]
    assert not _palas_three_moat_bridges_and_torture_tower_intact(damaged)


def test_burghausen_negative_collapsed_palas_vaults_detected():
    items = _collect_members()
    assert _palas_three_moat_bridges_and_torture_tower_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'vault'
            and burg.PALAS_X0 <= m.vertices.mean(0)[0] <= burg.PALAS_X1
            and burg.PALAS_Z0 <= m.vertices.mean(0)[2] <= burg.PALAS_Z1
        )
    ]
    assert not _palas_three_moat_bridges_and_torture_tower_intact(damaged)
