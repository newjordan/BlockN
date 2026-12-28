"""Structural verification and negative damage tests for Castillo de Belmonte (Cuenca, Spain)."""
from __future__ import annotations

from collections import Counter
from math import hypot
import numpy as np

from core.architecture import neon_citadel_belmonte as bel
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('belmonte')())


def _six_star_towers_mudejar_patio_and_artesonado_intact(items) -> bool:
    """Verify all 6 star-plan drum towers, Mudéjar brick patio cloisters, rib vaults & Artesonado ceilings."""
    # 1. All 6 star-plan cylindrical towers have machicolated corbel crowns intact
    for cx, cz, _, rt, top_y in bel.STAR_TOWERS:
        corbels = [
            m for r, m in items
            if r == 'corbel'
            and hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < rt + 1.5
            and m.vertices.mean(0)[1] > top_y - 1.5
        ]
        if len(corbels) < 30:
            return False

    # 2. Inner Mudéjar red-brick Patio de Armas cloister walls intact (r < 11.5)
    mudejar_brick = [
        m for r, m in items
        if r == 'brick' and hypot(m.vertices.mean(0)[0], m.vertices.mean(0)[2]) < 11.5
    ]
    if len(mudejar_brick) < 250:
        return False

    # 3. Palace Gothic rib vaults & upper coffered Mudéjar Artesonado timber ceilings intact
    vaults = [m for r, m in items if r == 'vault']
    if len(vaults) < 90:
        return False
    artesonado_beams = [
        m for r, m in items
        if r == 'timber' and m.vertices.mean(0)[1] > 15.0
    ]
    if len(artesonado_beams) < 16:
        return False

    # 4. Outer Pilgrims' Gate iron portcullis grate present at r > 20m
    gate_iron = [
        m for r, m in items
        if r == 'iron' and hypot(m.vertices.mean(0)[0], m.vertices.mean(0)[2]) > 20.0
    ]
    if len(gate_iron) < 6:
        return False

    return True


def test_belmonte_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in (
        'earth', 'bedrock', 'cliff', 'limestone', 'brick', 'terracotta',
        'vault', 'rib', 'stair', 'timber', 'oak', 'iron', 'gold', 'water',
    ):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_belmonte_star_towers_mudejar_patio_and_artesonado():
    items = _collect_members()
    assert _six_star_towers_mudejar_patio_and_artesonado_intact(items)


def test_belmonte_negative_removed_mudejar_cloister_detected():
    items = _collect_members()
    assert _six_star_towers_mudejar_patio_and_artesonado_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'brick' and hypot(m.vertices.mean(0)[0], m.vertices.mean(0)[2]) < 11.5)
    ]
    assert not _six_star_towers_mudejar_patio_and_artesonado_intact(damaged)


def test_belmonte_negative_collapsed_artesonado_ceiling_detected():
    items = _collect_members()
    assert _six_star_towers_mudejar_patio_and_artesonado_intact(items)
    damaged = [
        (r, m) for r, m in items
        if not (r == 'timber' and m.vertices.mean(0)[1] > 15.0)
    ]
    assert not _six_star_towers_mudejar_patio_and_artesonado_intact(damaged)
