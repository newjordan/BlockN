"""Structural verification and negative damage tests for Burg Eltz."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_eltz as eltz
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('eltz')())


def _spire_cluster_oriels_and_viaduct_intact(items) -> bool:
    """Verify 4-arch viaduct, all 6 cantilevered Gothic oriels (Erker), Fachwerk timbering & spire cluster apex."""
    # Check Kempenich peak gilded weathervane reaches >= 37.0m
    gold_max_y = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_max_y < eltz.PEAK_APEX_Y - 1.0:
        return False

    # Check all 4 viaduct stone arches span BRIDGE_Z0..BRIDGE_Z1
    bay = (eltz.BRIDGE_Z1 - eltz.BRIDGE_Z0) / eltz.BRIDGE_N_ARCHES
    for k in range(eltz.BRIDGE_N_ARCHES):
        zc = eltz.BRIDGE_Z0 + (k + 0.5) * bay
        arches = [
            m for r, m in items
            if r in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[2] - zc) < bay * 0.55
            and m.vertices.mean(0)[1] < 0.5
        ]
        if len(arches) < 7:
            return False

    # Check all 6 cantilevered Gothic Erker oriels carry conical blue-slate spires
    for ox, oz, yc, ro, sph in eltz.ORIELS:
        sp = [
            m for r, m in items
            if r == 'blueslate'
            and np.hypot(m.vertices.mean(0)[0] - ox, m.vertices.mean(0)[2] - oz) < ro + 0.6
            and m.vertices[:, 1].min() > yc + 3.5
        ]
        if len(sp) < 20:
            return False

    # Check abundant dark-oak Fachwerk half-timbering across the upper storeys
    timbers = [m for r, m in items if r == 'timber' and m.vertices.mean(0)[1] > 12.0]
    if len(timbers) < 120:
        return False
    return True


def test_eltz_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('cliff', 'water', 'ashlar', 'plaster', 'timber', 'blueslate', 'voussoir', 'stair', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_eltz_viaduct_fachwerk_and_oriels():
    items = _collect_members()
    assert _spire_cluster_oriels_and_viaduct_intact(items)


@pytest.mark.parametrize('oriel_idx', [0, 2, 5])
def test_eltz_negative_collapsed_oriel_detected(oriel_idx):
    items = _collect_members()
    assert _spire_cluster_oriels_and_viaduct_intact(items)
    ox, oz, yc, ro, _ = eltz.ORIELS[oriel_idx]
    damaged = [
        (r, m) for r, m in items
        if not (r == 'blueslate' and np.hypot(m.vertices.mean(0)[0] - ox, m.vertices.mean(0)[2] - oz) < ro + 0.6 and m.vertices[:, 1].min() > yc + 3.5)
    ]
    assert not _spire_cluster_oriels_and_viaduct_intact(damaged)


def test_eltz_negative_collapsed_viaduct_arch_detected():
    items = _collect_members()
    assert _spire_cluster_oriels_and_viaduct_intact(items)
    bay = (eltz.BRIDGE_Z1 - eltz.BRIDGE_Z0) / eltz.BRIDGE_N_ARCHES
    zc = eltz.BRIDGE_Z0 + 1.5 * bay
    damaged = [
        (r, m) for r, m in items
        if not (r in ('voussoir', 'keystone') and abs(m.vertices.mean(0)[2] - zc) < bay * 0.55 and m.vertices.mean(0)[1] < 0.5)
    ]
    assert not _spire_cluster_oriels_and_viaduct_intact(damaged)
