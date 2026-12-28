"""Structural verification and negative damage tests for Predjama Castle (`Predjamski grad`)."""
from __future__ import annotations

from collections import Counter
import numpy as np

from core.architecture import neon_citadel_predjama as pred
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('predjama')())


def _cavern_overhang_palace_secret_stair_and_bridge_intact(items) -> bool:
    """Verify overhanging karst cavern arch, 4-storey palace vaults, Erazem's secret cave stair & approach bridge."""
    # 1. Overhanging karst cavern ceiling arching above palace roofs (y >= CAVERN_ARCH_Y - 1.5, z < 0.0)
    overhang = [
        m for r, m in items
        if r in ('cliff', 'bedrock')
        and -12.0 <= m.vertices.mean(0)[0] <= 12.0
        and m.vertices[:, 1].max() >= pred.CLIFF_TOP_Y - 1.0
        and m.vertices[:, 2].min() < -3.0
    ]
    if len(overhang) < 8:
        return False

    # 2. Rib-vaulted Knights' Hall & barrel-vaulted Chapel intact inside palace
    vaults = [
        m for r, m in items
        if r == 'vault' and pred.PALACE_X0 <= m.vertices.mean(0)[0] <= pred.PALACE_X1
    ]
    if len(vaults) < 90:
        return False

    # 3. Erazem's Secret Cave Escape Staircase winding behind palace at z ~ SECRET_STAIR_Z
    secret_steps = [
        m for r, m in items
        if r == 'stair' and abs(m.vertices.mean(0)[2] - pred.SECRET_STAIR_Z) < 1.5
    ]
    if len(secret_steps) < 30:
        return False

    # 4. West cliffside approach timber drawbridge spans continuously from BRIDGE_X0 to BRIDGE_X1
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for r, m in items
        if r == 'oak' and m.vertices.mean(0)[0] < -12.5
    ]
    if len(planks) < 12:
        return False
    if min(lo[0] for lo, _ in planks) > pred.BRIDGE_X0 + 0.4 or max(hi[0] for _, hi in planks) < pred.BRIDGE_X1 - 0.4:
        return False

    return True


def test_predjama_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'water', 'earth', 'bedrock', 'cliff', 'limestone', 'terracotta',
        'vault', 'rib', 'stair', 'oak', 'timber', 'iron', 'gold',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_predjama_cavern_palace_secret_stair_and_bridge():
    items = _collect_members()
    assert _cavern_overhang_palace_secret_stair_and_bridge_intact(items)


def test_predjama_negative_collapsed_cavern_overhang_detected():
    items = _collect_members()
    assert _cavern_overhang_palace_secret_stair_and_bridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('cliff', 'bedrock')
            and -12.0 <= m.vertices.mean(0)[0] <= 12.0
            and m.vertices[:, 1].max() >= pred.CLIFF_TOP_Y - 1.0
        )
    ]
    assert not _cavern_overhang_palace_secret_stair_and_bridge_intact(damaged)


def test_predjama_negative_removed_erazem_secret_stair_detected():
    items = _collect_members()
    assert _cavern_overhang_palace_secret_stair_and_bridge_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'stair' and abs(m.vertices.mean(0)[2] - pred.SECRET_STAIR_Z) < 1.5)
    ]
    assert not _cavern_overhang_palace_secret_stair_and_bridge_intact(damaged)
