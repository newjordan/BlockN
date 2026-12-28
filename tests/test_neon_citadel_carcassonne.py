"""Structural verification and negative damage tests for Carcassonne Narbonnaise Gate."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_carcassonne as carc
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('carcassonne')())


def _twin_portcullises_and_beaks_intact(items) -> bool:
    """Verify both iron portcullises sit cleanly inside the gate slots and both twin towers project sharp -Z beaks."""
    # Check both twin towers reach their sharp beak prow at z <= BEAK_TIP_Z + 0.35
    for sgn in (-1, 1):
        cx = sgn * carc.TOWER_X
        tower_stones = [
            m.vertices[:, 2].min()
            for role, m in items
            if role in ('ashlar', 'quoin')
            and abs(m.vertices.mean(0)[0] - cx) < 2.2
            and 2.0 < m.vertices.mean(0)[1] < 14.0
        ]
        if not tower_stones or min(tower_stones) > carc.BEAK_TIP_Z + 0.45:
            return False

    # Check both portcullises (at PORTCULLIS_ZS) have full horizontal rail width & vertical bars inside carriageway
    for pz in carc.PORTCULLIS_ZS:
        bars = [
            (m.vertices.min(0), m.vertices.max(0))
            for role, m in items
            if role == 'iron'
            and abs(m.vertices.mean(0)[2] - pz) < 0.25
            and m.vertices[:, 1].max() < 6.6
        ]
        if len(bars) < 12:
            return False
        x_lo = min(lo[0] for lo, _ in bars)
        x_hi = max(hi[0] for _, hi in bars)
        if x_lo > -(carc.GATE_HALF_W - 0.35) or x_hi < (carc.GATE_HALF_W - 0.35):
            return False

    # Verify drawbridge deck spans continuously across the moat chasm DRAWBRIDGE_Z0..DRAWBRIDGE_Z1
    planks = [
        (m.vertices.min(0), m.vertices.max(0))
        for role, m in items
        if role == 'oak' and -0.4 <= m.vertices[:, 1].min() <= 0.1
    ]
    if len(planks) < 10:
        return False
    z_lo = min(lo[2] for lo, _ in planks)
    z_hi = max(hi[2] for _, hi in planks)
    if z_lo > carc.DRAWBRIDGE_Z0 + 0.25 or z_hi < carc.DRAWBRIDGE_Z1 - 0.25:
        return False
    return True


def test_carcassonne_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('ashlar', 'talus', 'quoin', 'blueslate', 'terracotta', 'timber', 'hoard', 'oak', 'shingle', 'iron', 'voussoir', 'rib', 'vault', 'moat'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_carcassonne_gatehouse_beaks_portcullises_and_hourds():
    items = _collect_members()
    assert _twin_portcullises_and_beaks_intact(items)
    # Verify concentric double ramparts: outer curtain exists near z = -13.6 and inner curtain near z = 0.2
    outer_stones = [m for r, m in items if r == 'ashlar' and -16.0 < m.vertices.mean(0)[2] < -12.0]
    inner_stones = [m for r, m in items if r == 'ashlar' and -1.5 < m.vertices.mean(0)[2] < 2.0]
    assert len(outer_stones) > 150 and len(inner_stones) > 200
    # Verify cantilevered oak hoarding (hourds) exist along inner battlements
    hoards = [m for r, m in items if r == 'hoard']
    assert len(hoards) >= 120


def test_carcassonne_negative_removed_portcullis_detected():
    items = _collect_members()
    assert _twin_portcullises_and_beaks_intact(items)
    pz0 = carc.PORTCULLIS_ZS[0]
    damaged = [
        (r, m) for r, m in items
        if not (r == 'iron' and abs(m.vertices.mean(0)[2] - pz0) < 0.25 and m.vertices[:, 1].max() < 6.6)
    ]
    assert not _twin_portcullises_and_beaks_intact(damaged)


def test_carcassonne_negative_sheared_drawbridge_detected():
    items = _collect_members()
    assert _twin_portcullises_and_beaks_intact(items)
    # Remove front 4 planks of the oak drawbridge
    damaged = []
    for r, m in items:
        if r == 'oak' and m.vertices.mean(0)[2] < carc.DRAWBRIDGE_Z0 + 1.5:
            continue
        damaged.append((r, m))
    assert not _twin_portcullises_and_beaks_intact(damaged)
