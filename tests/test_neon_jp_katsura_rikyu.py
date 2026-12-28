"""Structural verification and negative damage tests for Katsura Imperial Villa."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_katsura_rikyu as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _tsukimi_outrigger_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of floodplain stilt, nuki brace, kusabi wedge, cantilevered outrigger & fascia."""
    sx, sy, sz = monument.TSUKIMI_DAI_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "nuki", "kusabi", "kanawa_a", "kanawa_b", "shachi_sen"):
            continue
        c = mesh.bounds.mean(0)
        if not (sx - 0.65 < c[0] < sx + 1.50 and sz - 1.95 < c[2] < sz + 1.25 and 0.1 < c[1] < sy + 0.3):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "nuki", "kusabi", "kanawa_a", "kanawa_b", "shachi_sen")):
        return False

    stilt = parts["hashira"][0]
    nuki = parts["nuki"][0]
    wed = parts["kusabi"][0]
    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    pin = parts["shachi_sen"][0]

    # 1. Floodplain nuki tie pierces the stilt cleanly and is locked by the kusabi wedge
    nuki_locks = (
        nuki[0, 2] < stilt[0, 2] - 0.20
        and nuki[1, 2] > stilt[1, 2] + 0.50
        and abs(0.5 * (nuki[0, 0] + nuki[1, 0]) - sx) < 0.06
        and wed[0, 0] < stilt[0, 0] and wed[1, 0] > stilt[1, 0]
        and abs(wed[1, 2] - stilt[0, 2]) < 0.06
    )

    # 2. Cantilevered outrigger girder (kanawa_a) projects boldly over pond (-Z) & overlaps fascia (kanawa_b)
    outrigger_ok = (
        ka[0, 2] < sz - 1.65
        and ka[1, 2] > sz + 0.85
        and abs(0.5 * (ka[0, 0] + ka[1, 0]) - sx) < 0.06
        and kb[0, 0] < sx - 0.35 and kb[1, 0] > sx + 1.00
        and abs(0.5 * (kb[0, 2] + kb[1, 2]) - sz) < 0.06
        and min(ka[1, 1], kb[1, 1]) - max(ka[0, 1], kb[0, 1]) > 0.10
    )

    # 3. Vertical hardwood shachi-sen peg locks stilt head -> outrigger girder -> orthogonal fascia beam!
    pin_ok = (
        pin[0, 1] < stilt[1, 1] - 0.20
        and pin[1, 1] > kb[1, 1] + 0.08
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.05
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.05
    )

    return bool(nuki_locks and outrigger_ok and pin_ok)


def test_registered_and_watertight(built):
    assert "katsura_rikyu" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("katsura_rikyu") is monument.members
    assert len(built) > 3500
    assert all(m.is_volume for _, m in built)


def test_tsukimi_dai_over_pond_stilts_and_gepparo(built):
    # Bamboo moon-viewing deck slats cantilever cleanly out over the mirror pond (z < -4.5)!
    slats = [m for r, m in built if r == "tread" and m.bounds[0, 2] < -4.5]
    assert len(slats) >= 20

    # Floodplain stilts elevate Ko-Shoin & Chu-Shoin > 2.0m above garden ground
    stilts = [m for r, m in built if r == "stilt"]
    assert len(stilts) >= 28

    # Gepparo lakeside pavilion on east peninsula (x > 6.0, z < -1.0) with curved boat-bottom ribs
    gepparo_ribs = [m for r, m in built if r == "truss" and m.bounds.mean(0)[0] > 6.0]
    assert len(gepparo_ribs) == 7


def test_tsukimi_outrigger_locked(built):
    assert _tsukimi_outrigger_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("nuki", (0.35, 0.0, 0.0)),
        ("nuki", (0.0, 0.0, 0.85)),
        ("kusabi", (0.0, 0.0, -0.45)),
        ("kanawa_a", (0.35, 0.0, 0.0)),
        ("kanawa_a", (0.0, 0.45, 0.0)),
        ("kanawa_a", (0.0, 0.0, 0.65)),
        ("kanawa_b", (0.0, 0.45, 0.0)),
        ("kanawa_b", (0.0, 0.0, 0.40)),
        ("shachi_sen", (0.0, 0.55, 0.0)),
        ("shachi_sen", (0.30, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.30)),
    ],
)
def test_tsukimi_outrigger_damage_detected(built, role, delta):
    assert not _tsukimi_outrigger_locked(built, shift_role=role, delta=delta)
