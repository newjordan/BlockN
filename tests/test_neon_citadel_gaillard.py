"""Structural verification and negative damage tests for Château Gaillard."""
from __future__ import annotations

from collections import Counter
from math import cos, pi, sin, tau
import numpy as np
import pytest

from core.architecture import neon_citadel_gaillard as gail
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('gaillard')())


def _scallops_and_donjon_buttresses_intact(items) -> bool:
    """Verify all 16 convex inner curtain scallops and all 14 inverted-pyramid Donjon machicolation buttresses."""
    # Check all 16 convex semicircular scallops around the elliptical Inner Bailey
    for k in range(gail.N_SCALLOPS):
        ang = -0.5 * pi + k * tau / gail.N_SCALLOPS
        sx = gail.INNER_CX + gail.INNER_RX * cos(ang)
        sz = gail.INNER_CZ + gail.INNER_RZ * sin(ang)
        lobe_stones = [
            m for role, m in items
            if role in ('limestone', 'coping')
            and np.hypot(m.vertices.mean(0)[0] - sx, m.vertices.mean(0)[2] - sz) < gail.SCALLOP_R + 0.5
            and 6.0 <= m.vertices.mean(0)[1] <= gail.SCALLOP_Y_TOP + 2.0
        ]
        if len(lobe_stones) < 25:
            return False

    # Check all 14 inverted-pyramid stone machicolation buttresses crowning the Beaked Donjon
    corbels = [
        m for role, m in items
        if role == 'corbel'
        and np.hypot(m.vertices.mean(0)[0] - gail.DONJON_CX, m.vertices.mean(0)[2] - gail.DONJON_CZ) < gail.DONJON_R + 1.5
        and 15.5 <= m.vertices.mean(0)[1] <= 21.0
    ]
    if len(corbels) != gail.N_INVERTED_BUTTRESSES:
        return False

    # Check oak drawbridge spans the rock-cut ditch between Outer and Middle Baileys (z in [-21.8, -15.6])
    planks = [m for role, m in items if role == 'oak' and -22.0 <= m.vertices.mean(0)[2] <= -15.4]
    if len(planks) < 9:
        return False
    return True


def test_gaillard_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('chalk', 'cliff', 'water', 'limestone', 'talus', 'corbel', 'voussoir', 'vault', 'oak', 'stair'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_gaillard_scalloped_curtain_and_donjon_buttresses():
    items = _collect_members()
    assert _scallops_and_donjon_buttresses_intact(items)


@pytest.mark.parametrize('scallop_idx', [0, 5, 11])
def test_gaillard_negative_breached_scallop_lobe_detected(scallop_idx):
    items = _collect_members()
    assert _scallops_and_donjon_buttresses_intact(items)
    ang = -0.5 * pi + scallop_idx * tau / gail.N_SCALLOPS
    sx = gail.INNER_CX + gail.INNER_RX * cos(ang)
    sz = gail.INNER_CZ + gail.INNER_RZ * sin(ang)
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('limestone', 'coping')
            and np.hypot(m.vertices.mean(0)[0] - sx, m.vertices.mean(0)[2] - sz) < gail.SCALLOP_R + 0.5
            and m.vertices.mean(0)[1] >= 6.0
        )
    ]
    assert not _scallops_and_donjon_buttresses_intact(damaged)


def test_gaillard_negative_missing_machicolation_buttress_detected():
    items = _collect_members()
    assert _scallops_and_donjon_buttresses_intact(items)
    damaged = []
    removed = False
    for r, m in items:
        if not removed and r == 'corbel' and 15.5 <= m.vertices.mean(0)[1] <= 21.0:
            removed = True
            continue
        damaged.append((r, m))
    assert removed
    assert not _scallops_and_donjon_buttresses_intact(damaged)
