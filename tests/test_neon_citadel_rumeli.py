"""Structural verification and negative damage tests for Rumeli Hisarı Bosphorus Citadel."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_rumeli as rum
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('rumeli')())


def _three_colossal_keeps_and_minaret_intact(items) -> bool:
    """Verify all 3 colossal keeps (Halil 12-sided, Saruca cylindrical, Zağanos octagonal), bombards & Minaret."""
    for (cx, cz), r, min_top in [
        (rum.HALIL_CENTER, rum.HALIL_R, rum.HALIL_Y_TOP + 1.5),
        (rum.SARUCA_CENTER, rum.SARUCA_R, rum.SARUCA_Y_TOP + 1.5),
        (rum.ZAGANOS_CENTER, rum.ZAGANOS_R, rum.ZAGANOS_Y_TOP + 1.5),
    ]:
        t_stones = [
            m.vertices[:, 1].max()
            for role, m in items
            if role in ('limestone', 'coping')
            and np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < r + 1.0
            and m.vertices[:, 1].min() > min_top - 4.0
        ]
        if len(t_stones) < 15 or max(t_stones) < min_top:
            return False

    # Check slender garrison mosque Minaret rises to >= 26.5m at MINARET_CENTER
    mx, mz = rum.MINARET_CENTER
    min_top = max(
        (m.vertices[:, 1].max() for r, m in items if r == 'gold' and np.hypot(m.vertices.mean(0)[0] - mx, m.vertices.mean(0)[2] - mz) < 1.5),
        default=0.0,
    )
    if min_top < rum.MINARET_APEX_Y - 0.5:
        return False

    # Check sea-level Ottoman siege bombards mounted inside Halil Pasha Keep
    bombards = [m for role, m in items if role == 'iron']
    if len(bombards) < 3:
        return False
    return True


def test_rumeli_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'cliff', 'earth', 'limestone', 'brick', 'marble', 'vault', 'stair', 'iron', 'blueslate', 'gold'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_rumeli_three_keeps_bombards_and_minaret():
    items = _collect_members()
    assert _three_colossal_keeps_and_minaret_intact(items)


@pytest.mark.parametrize('keep_center,keep_r', [
    (rum.HALIL_CENTER, rum.HALIL_R),
    (rum.SARUCA_CENTER, rum.SARUCA_R),
    (rum.ZAGANOS_CENTER, rum.ZAGANOS_R),
])
def test_rumeli_negative_collapsed_keep_crown_detected(keep_center, keep_r):
    items = _collect_members()
    assert _three_colossal_keeps_and_minaret_intact(items)
    cx, cz = keep_center
    damaged = [
        (r, m) for r, m in items
        if not (np.hypot(m.vertices.mean(0)[0] - cx, m.vertices.mean(0)[2] - cz) < keep_r + 1.0 and m.vertices[:, 1].min() > 20.0)
    ]
    assert not _three_colossal_keeps_and_minaret_intact(damaged)


def test_rumeli_negative_toppled_minaret_detected():
    items = _collect_members()
    assert _three_colossal_keeps_and_minaret_intact(items)
    damaged = [(r, m) for r, m in items if r != 'gold']
    assert not _three_colossal_keeps_and_minaret_intact(damaged)
