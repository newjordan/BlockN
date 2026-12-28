"""Structural verification and negative damage tests for Mont-Saint-Michel."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_mont_saint_michel as msm
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('mont_saint_michel')())


def _merveille_buttresses_and_spire_intact(items) -> bool:
    """Verify all 9 colossal north buttresses of La Merveille, open-air cloister, and Archangel spire apex."""
    # Check spire apex reaches >= 54.5m with gilded Archangel finial
    gold_max_y = max((m.vertices[:, 1].max() for r, m in items if r == 'gold'), default=0.0)
    if gold_max_y < msm.SPIRE_APEX_Y - 1.2:
        return False

    # Check all 9 stepped Gothic buttresses along the north face of La Merveille (z > MERVEILLE_Z_NORTH + 0.5)
    bay_w = (msm.MERVEILLE_X1 - msm.MERVEILLE_X0) / (msm.N_MERVEILLE_BUTTRESSES - 1)
    for k in range(msm.N_MERVEILLE_BUTTRESSES):
        bx = msm.MERVEILLE_X0 + k * bay_w
        b_stones = [
            m for role, m in items
            if role in ('ashlar', 'coping', 'trim')
            and abs(m.vertices.mean(0)[0] - bx) < 0.75
            and m.vertices.mean(0)[2] > msm.MERVEILLE_Z_NORTH + 0.55
        ]
        if len(b_stones) < 5:
            return False

    # Check perched open-air Gothic cloister colonnettes on Level 3 (y in [16.4, 20.5])
    cl_cols = [
        m for role, m in items
        if role == 'quoin'
        and msm.MERVEILLE_X0 <= m.vertices.mean(0)[0] <= 0.5
        and msm.MERVEILLE_Y_CLOISTER <= m.vertices.mean(0)[1] <= msm.MERVEILLE_Y_CLOISTER + 3.5
    ]
    if len(cl_cols) < 40:
        return False
    return True


def test_mont_saint_michel_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'bedrock', 'cliff', 'ashlar', 'limestone', 'blueslate', 'terracotta', 'vault', 'rib', 'voussoir', 'quoin', 'gold', 'earth'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_mont_saint_michel_merveille_and_spire():
    items = _collect_members()
    assert _merveille_buttresses_and_spire_intact(items)


@pytest.mark.parametrize('buttress_idx', [0, 4, 8])
def test_mont_saint_michel_negative_collapsed_buttress_detected(buttress_idx):
    items = _collect_members()
    assert _merveille_buttresses_and_spire_intact(items)
    bay_w = (msm.MERVEILLE_X1 - msm.MERVEILLE_X0) / (msm.N_MERVEILLE_BUTTRESSES - 1)
    bx = msm.MERVEILLE_X0 + buttress_idx * bay_w
    damaged = [
        (r, m) for r, m in items
        if not (abs(m.vertices.mean(0)[0] - bx) < 0.75 and m.vertices.mean(0)[2] > msm.MERVEILLE_Z_NORTH + 0.55)
    ]
    assert not _merveille_buttresses_and_spire_intact(damaged)


def test_mont_saint_michel_negative_toppled_archangel_spire_detected():
    items = _collect_members()
    assert _merveille_buttresses_and_spire_intact(items)
    damaged = [(r, m) for r, m in items if r != 'gold']
    assert not _merveille_buttresses_and_spire_intact(damaged)
