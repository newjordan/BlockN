"""Structural verification and negative damage tests for Château de Chenonceau."""
from __future__ import annotations

from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_citadel_chenonceau as chen
from core.architecture.neon_citadel_monuments import builder


def _collect_members():
    return list(builder('chenonceau')())


def _five_river_arches_ballroom_and_marques_intact(items) -> bool:
    """Verify all 5 stone river arches spanning the Cher, checkered marble Ballroom floor & Tour des Marques."""
    bay = (chen.GALLERY_Z1 - chen.GALLERY_Z0) / chen.GALLERY_N_ARCHES
    for k in range(chen.GALLERY_N_ARCHES):
        zc = chen.GALLERY_Z0 + (k + 0.5) * bay
        arches = [
            m for role, m in items
            if role in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[2] - zc) < bay * 0.55
            and abs(m.vertices.mean(0)[0]) < chen.GALLERY_HW + 0.5
            and m.vertices.mean(0)[1] < chen.GALLERY_FLOOR_Y + 0.5
        ]
        if len(arches) < 11:
            return False

    # Check checkered marble tiles inside the Grand Ballroom Gallery
    tiles = [
        m for role, m in items
        if role == 'marble'
        and chen.GALLERY_Z0 < m.vertices.mean(0)[2] < chen.GALLERY_Z1
        and abs(m.vertices.mean(0)[1] - chen.GALLERY_FLOOR_Y) < 0.4
    ]
    if len(tiles) < 40:
        return False

    # Check detached Tour des Marques keep rises above y = 29m on north forecourt
    mx, mz = chen.MARQUES_CENTER
    marq_top = max(
        (m.vertices[:, 1].max() for r, m in items if r == 'blueslate' and np.hypot(m.vertices.mean(0)[0] - mx, m.vertices.mean(0)[2] - mz) < chen.MARQUES_R + 1.0),
        default=0.0,
    )
    if marq_top < 29.0:
        return False
    return True


def test_chenonceau_watertight_and_monumental():
    items = _collect_members()
    assert len(items) >= 4000, f'expected monumental member count >= 4000, got {len(items)}'
    counts = Counter(role for role, _ in items)
    for required in ('water', 'limestone', 'quoin', 'trim', 'blueslate', 'marble', 'darkstone', 'voussoir', 'vault', 'timber', 'oak', 'gold', 'stair'):
        assert counts[required] > 0, f'missing architectural role {required}'

    for idx, (role, mesh) in enumerate(items):
        assert np.isfinite(mesh.vertices).all(), f'non-finite vertices at {idx} ({role})'
        assert mesh.is_volume, f'non-watertight member at {idx} ({role})'
        assert mesh.volume > 1e-6, f'zero/negative volume at {idx} ({role})'


def test_chenonceau_river_arches_ballroom_and_marques():
    items = _collect_members()
    assert _five_river_arches_ballroom_and_marques_intact(items)


@pytest.mark.parametrize('arch_idx', [0, 2, 4])
def test_chenonceau_negative_collapsed_river_arch_detected(arch_idx):
    items = _collect_members()
    assert _five_river_arches_ballroom_and_marques_intact(items)
    bay = (chen.GALLERY_Z1 - chen.GALLERY_Z0) / chen.GALLERY_N_ARCHES
    zc = chen.GALLERY_Z0 + (arch_idx + 0.5) * bay
    damaged = [
        (r, m) for r, m in items
        if not (
            r in ('voussoir', 'keystone')
            and abs(m.vertices.mean(0)[2] - zc) < bay * 0.55
            and m.vertices.mean(0)[1] < chen.GALLERY_FLOOR_Y + 0.5
        )
    ]
    assert not _five_river_arches_ballroom_and_marques_intact(damaged)


def test_chenonceau_negative_removed_tour_des_marques_detected():
    items = _collect_members()
    assert _five_river_arches_ballroom_and_marques_intact(items)
    mx, mz = chen.MARQUES_CENTER
    damaged = [
        (r, m) for r, m in items
        if not (np.hypot(m.vertices.mean(0)[0] - mx, m.vertices.mean(0)[2] - mz) < chen.MARQUES_R + 1.0)
    ]
    assert not _five_river_arches_ballroom_and_marques_intact(damaged)
