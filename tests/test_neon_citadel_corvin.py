"""Structural verification and negative damage tests for Corvin Castle."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_corvin as corv
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('corvin')())


def _viaduct_ne_boisa_and_knights_hall_intact(items) -> bool:
    """Verify 4-pier canyon viaduct, 5-column vaulted Knights' Hall & 4-arch Ne Boisa Keep gallery."""
    # Check all 5 central octagonal marble columns inside the ground-floor Knights' Hall
    xc = 0.5 * (corv.KNIGHTS_HALL_X0 + corv.KNIGHTS_HALL_X1)
    hall_cols = [
        m for role, m in items
        if role == 'marble'
        and abs(m.vertices.mean(0)[0] - xc) < 0.6
        and corv.KNIGHTS_HALL_Z0 < m.vertices.mean(0)[2] < corv.KNIGHTS_HALL_Z1
        and m.vertices[:, 1].max() < 6.0
    ]
    if len(hall_cols) != corv.N_HALL_COLS:
        return False

    # Check soaring 4-pier viaduct oak roadway spans BRIDGE_X0..BRIDGE_X1 at BRIDGE_Z
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for role, m in items
        if role == 'oak' and abs(m.vertices.mean(0)[2] - corv.BRIDGE_Z) < 2.2
    ]
    if len(planks) < 25:
        return False
    if min(lo[0] for lo, _ in planks) > corv.BRIDGE_X0 + 0.3 or max(hi[0] for _, hi in planks) < corv.BRIDGE_X1 - 0.3:
        return False

    # Check all 4 arches of the elevated Galeria Ne Boisa bridge (x = 15..25 at z = 2.0)
    gbay = (corv.GALLERY_X1 - corv.GALLERY_X0) / corv.GALLERY_N_ARCHES
    for k in range(corv.GALLERY_N_ARCHES):
        ax = corv.GALLERY_X0 + (k + 0.5) * gbay
        arches = [
            m for role, m in items
            if role in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[0] - ax) < gbay * 0.55
            and abs(m.vertices.mean(0)[2] - corv.NE_BOISA_CZ) < 2.0
        ]
        if len(arches) < 6:
            return False
    return True


def test_corvin_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('cliff', 'water', 'limestone', 'marble', 'terracotta', 'plaster', 'voussoir', 'oak', 'timber', 'iron', 'gold', 'stair'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_corvin_viaduct_knights_hall_and_ne_boisa():
    items = _collect_members()
    assert _viaduct_ne_boisa_and_knights_hall_intact(items)


def test_corvin_negative_removed_knights_hall_column_detected():
    items = _collect_members()
    assert _viaduct_ne_boisa_and_knights_hall_intact(items)
    xc = 0.5 * (corv.KNIGHTS_HALL_X0 + corv.KNIGHTS_HALL_X1)
    damaged = []
    removed = False
    for r, m in items:
        if not removed and r == 'marble' and abs(m.vertices.mean(0)[0] - xc) < 0.6 and m.vertices[:, 1].max() < 6.0:
            removed = True
            continue
        damaged.append((r, m))
    assert removed
    assert not _viaduct_ne_boisa_and_knights_hall_intact(damaged)


@pytest.mark.parametrize('arch_idx', [0, 3])
def test_corvin_negative_collapsed_ne_boisa_gallery_arch_detected(arch_idx):
    items = _collect_members()
    assert _viaduct_ne_boisa_and_knights_hall_intact(items)
    gbay = (corv.GALLERY_X1 - corv.GALLERY_X0) / corv.GALLERY_N_ARCHES
    ax = corv.GALLERY_X0 + (arch_idx + 0.5) * gbay
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[0] - ax) < gbay * 0.55
            and abs(m.vertices.mean(0)[2] - corv.NE_BOISA_CZ) < 2.0
        )
    ]
    assert not _viaduct_ne_boisa_and_knights_hall_intact(damaged)
