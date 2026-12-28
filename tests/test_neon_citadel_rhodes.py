"""Structural verification and negative damage tests for the Palace of the Grand Master of Rhodes."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_rhodes as rhod
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('rhodes')())


def _rhodes_gate_bridge_and_magazines_intact(items) -> bool:
    """Verify 3-arch foss bridge, twin horseshoe gate towers, subterranean magazines & marble courtyard mosaic."""
    # Check all 3 stone bridge arches span BRIDGE_Z0..BRIDGE_Z1 across the dry foss
    bay = (rhod.BRIDGE_Z1 - rhod.BRIDGE_Z0) / rhod.BRIDGE_N_ARCHES
    for k in range(rhod.BRIDGE_N_ARCHES):
        zc = rhod.BRIDGE_Z0 + (k + 0.5) * bay
        arches = [
            m for role, m in items
            if role in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[2] - zc) < bay * 0.55
            and abs(m.vertices.mean(0)[0]) < 3.0
            and m.vertices.mean(0)[1] < 0.5
        ]
        if len(arches) < 7:
            return False

    # Check both twin horseshoe gate towers stand tall above y = 21.0
    for sgn in (-1, 1):
        cx = sgn * rhod.GATE_TOWER_X
        t_stones = [
            m.vertices[:, 1].max()
            for role, m in items
            if role in ('sandstone', 'coping')
            and np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - rhod.GATE_TOWER_Z) < rhod.GATE_TOWER_R + 0.8
            and m.vertices[:, 1].min() > 18.0
        ]
        if len(t_stones) < 15 or max(t_stones) < rhod.GATE_Y_TOP + 1.5:
            return False

    # Check subterranean bomb-proof vaulted supply magazines exist beneath y = 0.0
    sub_vaults = [m for role, m in items if role == 'vault' and m.vertices[:, 1].max() < 0.0]
    if len(sub_vaults) < 90:
        return False

    # Check black-and-white geometric marble courtyard tiles exist inside COURT_HX x COURT_HZ
    mosaic = [
        m for role, m in items
        if role == 'marble'
        and abs(m.vertices.mean(0)[0]) < rhod.COURT_HX
        and abs(m.vertices.mean(0)[2]) < rhod.COURT_HZ
        and m.vertices[:, 1].max() < 0.25
    ]
    if len(mosaic) < 40:
        return False
    return True


def test_rhodes_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('sandstone', 'limestone', 'talus', 'marble', 'darkstone', 'corbel', 'voussoir', 'vault', 'rib', 'stair', 'iron', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_rhodes_fortifications_bridge_and_magazines():
    items = _collect_members()
    assert _rhodes_gate_bridge_and_magazines_intact(items)


@pytest.mark.parametrize('arch_idx', [0, 1, 2])
def test_rhodes_negative_collapsed_foss_bridge_arch_detected(arch_idx):
    items = _collect_members()
    assert _rhodes_gate_bridge_and_magazines_intact(items)
    bay = (rhod.BRIDGE_Z1 - rhod.BRIDGE_Z0) / rhod.BRIDGE_N_ARCHES
    zc = rhod.BRIDGE_Z0 + (arch_idx + 0.5) * bay
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[2] - zc) < bay * 0.55
            and abs(m.vertices.mean(0)[0]) < 3.0
            and m.vertices.mean(0)[1] < 0.5
        )
    ]
    assert not _rhodes_gate_bridge_and_magazines_intact(damaged)


def test_rhodes_negative_collapsed_subterranean_magazines_detected():
    items = _collect_members()
    assert _rhodes_gate_bridge_and_magazines_intact(items)
    damaged = [(r, m) for r, m in items if not (r == 'vault' and m.vertices[:, 1].max() < 0.0)]
    assert not _rhodes_gate_bridge_and_magazines_intact(damaged)
