"""Structural verification and negative damage tests for Castillo de Almodóvar del Río."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_almodovar as almo
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('almodovar')())


def _albarrana_bridge_and_aljibe_intact(items) -> bool:
    """Verify detached octagonal Albarrana Tower, soaring single-arch bridge, and subterranean Aljibe cistern."""
    ax, az = almo.ALBARRANA_CENTER
    # Check detached octagonal Albarrana rises to >= 28.0m at ALBARRANA_CENTER
    alb_top = max(
        (m.vertices[:, 1].max() for r, m in items if r in ('sandstone', 'coping') and np.hypot(m.vertices.mean(0)[0] - ax, m.vertices.mean(0)[2] - az) < almo.ALBARRANA_R + 0.8),
        default=0.0,
    )
    if alb_top < almo.ALBARRANA_Y_TOP + 1.5:
        return False

    # Check soaring single-arch bridge voussoirs spanning x in [14.5, 20.5] at y ~ 6..9m
    arch_stones = [
        m for r, m in items
        if r in ('voussoir', 'keystone')
        and almo.ALBARRANA_BRIDGE_X0 <= m.vertices.mean(0)[0] <= almo.ALBARRANA_BRIDGE_X1
        and abs(m.vertices.mean(0)[2] - az) < 1.8
        and 5.0 <= m.vertices.mean(0)[1] <= 9.5
    ]
    if len(arch_stones) < 9:
        return False

    # Check removable oak drawbridge section on the Albarrana bridge
    oak_planks = [
        m for r, m in items
        if r == 'oak' and almo.ALBARRANA_BRIDGE_X0 <= m.vertices.mean(0)[0] <= almo.ALBARRANA_BRIDGE_X1
    ]
    if len(oak_planks) < 6:
        return False

    # Check subterranean vaulted Aljibe cistern beneath y = 0.0
    sub_vault = [m for r, m in items if r == 'vault' and m.vertices[:, 1].max() < 0.0]
    if len(sub_vault) < 30:
        return False
    return True


def test_almodovar_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('cliff', 'earth', 'sandstone', 'limestone', 'talus', 'voussoir', 'vault', 'oak', 'stair', 'water', 'marble', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_almodovar_albarrana_and_cistern():
    items = _collect_members()
    assert _albarrana_bridge_and_aljibe_intact(items)


def test_almodovar_negative_collapsed_albarrana_bridge_detected():
    items = _collect_members()
    assert _albarrana_bridge_and_aljibe_intact(items)
    _, az = almo.ALBARRANA_CENTER
    damaged = [
        (r, m) for r, m in items
        if not (r in ('voussoir', 'keystone') and almo.ALBARRANA_BRIDGE_X0 <= m.vertices.mean(0)[0] <= almo.ALBARRANA_BRIDGE_X1 and abs(m.vertices.mean(0)[2] - az) < 1.8)
    ]
    assert not _albarrana_bridge_and_aljibe_intact(damaged)


def test_almodovar_negative_removed_albarrana_drawbridge_detected():
    items = _collect_members()
    assert _albarrana_bridge_and_aljibe_intact(items)
    damaged = [(r, m) for r, m in items if r != 'oak']
    assert not _albarrana_bridge_and_aljibe_intact(damaged)
