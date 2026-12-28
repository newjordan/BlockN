"""Structural verification and negative damage tests for Fortezza di San Leo (Montefeltro, Italy)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_san_leo as leo
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('san_leo')())


def _twin_torrioni_mastio_vaults_and_drawbridge_intact(items) -> bool:
    """Verify twin battered Torrioni + stairs, Mastio/Cagliostro rib vaults & Porta di San Leo drawbridge."""
    # 1. Both colossal battered Torrioni have machicolated crowns & internal spiral staircases
    for cx, cz, _, rt, top_y in (leo.TORRIONE_W, leo.TORRIONE_E):
        corbels = [
            m for r, m in items
            if r == 'corbel'
            and hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < rt + 1.8
            and m.vertices.mean(0)[1] > top_y - 1.5
        ]
        if len(corbels) < 35:
            return False
        stairs = [
            m for r, m in items
            if r == 'stair'
            and hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < 2.2
        ]
        if len(stairs) < 50:
            return False

    # 2. Mastio Keep & Cagliostro subterranean rib vaults intact (6 rib_vault_bay -> >= 100 vault web stones)
    mastio_vaults = [
        m for r, m in items
        if r == 'vault'
        and leo.MASTIO_X0 <= m.vertices.mean(0)[0] <= leo.MASTIO_X1
        and leo.MASTIO_Z0 <= m.vertices.mean(0)[2] <= leo.MASTIO_Z1
    ]
    if len(mastio_vaults) < 100:
        return False

    # 3. Porta di San Leo drawbridge spans continuously across chasm BRIDGE_Z0 .. BRIDGE_Z1
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'oak' and m.vertices.mean(0)[2] < -12.5
    ]
    if len(planks) < 10:
        return False
    if min(lo[2] for lo, _ in planks) > leo.BRIDGE_Z0 + 0.4 or max(hi[2] for _, hi in planks) < leo.BRIDGE_Z1 - 0.4:
        return False

    return True


def test_san_leo_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'earth', 'bedrock', 'cliff', 'sandstone', 'brick', 'terracotta',
        'vault', 'rib', 'stair', 'timber', 'oak', 'iron', 'bronze', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_san_leo_torrioni_mastio_and_drawbridge():
    items = _collect_members()
    assert _twin_torrioni_mastio_vaults_and_drawbridge_intact(items)


def test_san_leo_negative_collapsed_cagliostro_vaults_detected():
    items = _collect_members()
    assert _twin_torrioni_mastio_vaults_and_drawbridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'vault'
            and leo.MASTIO_X0 <= m.vertices.mean(0)[0] <= leo.MASTIO_X1
            and leo.MASTIO_Z0 <= m.vertices.mean(0)[2] <= leo.MASTIO_Z1
        )
    ]
    assert not _twin_torrioni_mastio_vaults_and_drawbridge_intact(damaged)


def test_san_leo_negative_severed_chasm_drawbridge_detected():
    items = _collect_members()
    assert _twin_torrioni_mastio_vaults_and_drawbridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'oak' and m.vertices.mean(0)[2] < -17.0)
    ]
    assert not _twin_torrioni_mastio_vaults_and_drawbridge_intact(damaged)
