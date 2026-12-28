"""Structural verification and negative damage tests for Castel Nuovo (Maschio Angioino, Naples)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_castel_nuovo as cn
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('castel_nuovo')())


def _triumphal_arch_five_towers_and_star_vault_intact(items) -> bool:
    """Verify the White Carrara Marble Triumphal Arch, all 5 Aragonese towers & Hall of the Barons Star Vault."""
    # 1. White Carrara Marble Triumphal Arch wedged at x ~ ARCH_X, rising from portal to curved pediment
    marble_blocks = [
        m for r, m in items
        if r in ('marble', 'marble_trim')
        and abs(m.vertices.mean(0)[0] - cn.ARCH_X) < 3.8
        and abs(m.vertices.mean(0)[2] - cn.ARCH_Z) < 5.0
    ]
    if len(marble_blocks) < 60:
        return False
    if max(m.vertices[:, 1].max() for m in marble_blocks) < cn.ARCH_TOP_Y - 0.5:
        return False

    # 2. All 5 massive Aragonese cylindrical towers present with volcanic scarp & machicolated crown
    for cx, cz, _, r_shaft, top_y in cn.TOWERS:
        t_corbels = [
            m for r, m in items
            if r == 'corbel'
            and hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < r_shaft + 1.5
            and m.vertices.mean(0)[1] > top_y - 1.5
        ]
        if len(t_corbels) < 30:
            return False

    # 3. Hall of the Barons Catalan-Gothic 16-rib Star Vault intact above BARONS_SPRING_Y
    star_ribs = [
        m for r, m in items
        if r == 'rib'
        and abs(m.vertices.mean(0)[0] - cn.BARONS_CX) < cn.BARONS_HALF
        and abs(m.vertices.mean(0)[2] - cn.BARONS_CZ) < cn.BARONS_HALF
        and m.vertices.mean(0)[1] >= cn.BARONS_SPRING_Y - 0.5
    ]
    if len(star_ribs) < 120:
        return False

    # 4. Moat entrance bridge continuously connects counterscarp to Triumphal Arch
    bridge_deck = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'flagstone' and abs(m.vertices.mean(0)[2]) < 2.2 and m.vertices.mean(0)[0] < -20.0
    ]
    if not bridge_deck:
        return False
    if min(lo[0] for lo, _ in bridge_deck) > cn.BRIDGE_X0 + 0.5:
        return False

    return True


def test_castel_nuovo_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'water', 'basalt', 'tuff', 'marble', 'marble_trim', 'corbel',
        'vault', 'rib', 'stair', 'flagstone', 'terracotta', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_castel_nuovo_arch_towers_and_star_vault():
    items = _collect_members()
    assert _triumphal_arch_five_towers_and_star_vault_intact(items)


def test_castel_nuovo_negative_removed_triumphal_arch_detected():
    items = _collect_members()
    assert _triumphal_arch_five_towers_and_star_vault_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('marble', 'marble_trim')
            and abs(m.vertices.mean(0)[0] - cn.ARCH_X) < 3.8
            and abs(m.vertices.mean(0)[2] - cn.ARCH_Z) < 5.0
            and m.vertices.mean(0)[1] > 18.0
        )
    ]
    assert not _triumphal_arch_five_towers_and_star_vault_intact(damaged)


def test_castel_nuovo_negative_collapsed_barons_star_vault_detected():
    items = _collect_members()
    assert _triumphal_arch_five_towers_and_star_vault_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r == 'rib'
            and abs(m.vertices.mean(0)[0] - cn.BARONS_CX) < cn.BARONS_HALF
            and abs(m.vertices.mean(0)[2] - cn.BARONS_CZ) < cn.BARONS_HALF
            and m.vertices.mean(0)[1] >= cn.BARONS_SPRING_Y - 0.5
        )
    ]
    assert not _triumphal_arch_five_towers_and_star_vault_intact(damaged)
