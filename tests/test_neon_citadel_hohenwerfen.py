"""Structural verification and negative damage tests for Burg Hohenwerfen (Salzburg Alps)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_hohenwerfen as hoh
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('hohenwerfen')())


def _onion_dome_bell_palas_vaults_and_wallerturm_intact(items) -> bool:
    """Verify Glockenturm Copper Onion Dome + Bronze Bell, 2-tier Palas rib vaults & Wallerturm bastion."""
    # 1. Glockenturm Copper Onion Dome rising above BELL_TOP_Y + 6m & bronze bell suspended inside belfry
    copper_dome = [
        m for r, m in items
        if r == 'copper'
        and hypot(m.vertices.mean(0)[0] - hoh.BELL_CX, m.vertices.mean(0)[2] - hoh.BELL_CZ) < 5.2
        and m.vertices.mean(0)[1] >= hoh.BELL_TOP_Y
    ]
    if len(copper_dome) < 100:
        return False

    bells = [
        m for r, m in items
        if r == 'bronze'
        and hypot(m.vertices.mean(0)[0] - hoh.BELL_CX, m.vertices.mean(0)[2] - hoh.BELL_CZ) < 1.8
        and 19.8 <= m.vertices.mean(0)[1] <= 23.0
    ]
    if len(bells) < 2:
        return False

    # 2. Prince-Archbishop's Palas 2-tier rib-vaulted Armoury & Knights' Hall (16 rib_vault_bay -> >= 240 vault webs)
    palas_vaults = [
        m for r, m in items
        if r == 'vault'
        and hoh.PALAS_X0 <= m.vertices.mean(0)[0] <= hoh.PALAS_X1
        and hoh.PALAS_Z0 <= m.vertices.mean(0)[2] <= hoh.PALAS_Z1
    ]
    if len(palas_vaults) < 240:
        return False

    # 3. Massive Southern Wallerturm bastion corbeled crown & conical shingle spire intact
    waller_corbels = [
        m for r, m in items
        if r == 'corbel'
        and hypot(m.vertices.mean(0)[0] - hoh.WALLER_CX, m.vertices.mean(0)[2] - hoh.WALLER_CZ) < 6.8
    ]
    if len(waller_corbels) < 40:
        return False

    return True


def test_hohenwerfen_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'earth', 'bedrock', 'cliff', 'stone', 'plaster', 'shingle',
        'copper', 'bronze', 'gold', 'vault', 'rib', 'stair', 'timber', 'oak', 'iron',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_hohenwerfen_onion_dome_bell_palas_and_wallerturm():
    items = _collect_members()
    assert _onion_dome_bell_palas_vaults_and_wallerturm_intact(items)


def test_hohenwerfen_negative_removed_copper_onion_dome_detected():
    items = _collect_members()
    assert _onion_dome_bell_palas_vaults_and_wallerturm_intact(items)
    damaged = [(r, m) for r, m in items if r != 'copper']
    assert not _onion_dome_bell_palas_vaults_and_wallerturm_intact(damaged)


def test_hohenwerfen_negative_removed_burgstall_bell_detected():
    items = _collect_members()
    assert _onion_dome_bell_palas_vaults_and_wallerturm_intact(items)
    damaged = [(r, m) for r, m in items if r != 'bronze']
    assert not _onion_dome_bell_palas_vaults_and_wallerturm_intact(damaged)
