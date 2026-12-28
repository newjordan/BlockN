"""Structural verification and negative damage tests for Yakushi-ji Tōtō East Pagoda."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_yakushiji_toto as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _mokoshi_cantilever_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of main pillar, mokoshi post, piercing tie-beam, wedges, eaves plate, rafter & pin."""
    sx, sy, sz = monument.MOKOSHI_CANTILEVER_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "stilt", "kanawa_a", "kusabi", "keta", "kanawa_b", "shachi_sen", "masu"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 0.85 or not (sz - 0.90 < c[2] < sz + 1.95) or not (sy - 1.45 < c[1] < sy + 1.65):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "stilt", "kanawa_a", "kusabi", "keta", "kanawa_b", "shachi_sen", "masu")):
        return False

    main_p = parts["hashira"][0]
    out_p = parts["stilt"][0]
    tie = parts["kanawa_a"][0]
    plate = parts["keta"][0]
    rafter = parts["kanawa_b"][0]
    pin = parts["shachi_sen"][0]
    daito = parts["masu"][0]

    # 1. Horizontal mokoshi-hari tie bridges cleanly through BOTH main pillar & outer mokoshi post
    tie_ok = (
        tie[0, 2] < out_p[0, 2] - 0.12
        and tie[1, 2] > main_p[1, 2] + 0.12
        and abs(0.5 * (tie[0, 0] + tie[1, 0]) - sx) < 0.06
        and len(parts["kusabi"]) == 2
        and all(w[0, 1] < tie[1, 1] and w[1, 1] > tie[0, 1] for w in parts["kusabi"])
    )

    # 2. Sloped mokoshi pent rafter cantilevers past outer eaves plate & bears on main pillar
    rafter_ok = (
        rafter[0, 2] < plate[0, 2] - 0.45
        and rafter[1, 2] > main_p[0, 2] + 0.10
        and rafter[0, 1] < plate[1, 1]
        and rafter[1, 1] > plate[1, 1] + 0.45
        and abs(0.5 * (rafter[0, 0] + rafter[1, 0]) - sx) < 0.06
    )

    # 3. Vertical shachi-sen peg locks outer post -> tie-beam -> eaves plate -> sloped pent rafter!
    pin_ok = (
        pin[0, 1] < tie[0, 1] - 0.10
        and pin[1, 1] > plate[1, 1] + 0.15
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.05
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.05
        and daito[0, 1] <= main_p[1, 1] + 0.04
    )

    return bool(tie_ok and rafter_ok and pin_ok)


def test_registered_and_watertight(built):
    assert "yakushiji_toto" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("yakushiji_toto") is monument.members
    assert len(built) > 7000
    assert all(m.is_volume for _, m in built)


def test_six_roof_frozen_music_rhythm_and_suien_spire(built):
    # Central towering Shinbashira heart mast spanning > 19m continuously
    masts = [m for r, m in built if r == "shinbashira"]
    assert len(masts) == 1
    assert masts[0].bounds[1, 1] - masts[0].bounds[0, 1] > 19.0

    # Towering Sorin spire with 9 Kurin rings & Suien filigree rising past y = 28m!
    spire_gold = [m for r, m in built if r == "gold" and m.bounds[0, 1] > 21.5]
    assert len(spire_gold) >= 15
    assert max(m.bounds[1, 1] for m in spire_gold) > 28.2

    # 6 distinct roof tiers (3 mokoshi + 3 main roofs) spanning y = 4.3 .. 20.6
    kawara_ys = [m.bounds.mean(0)[1] for r, m in built if r == "kawara"]
    assert min(kawara_ys) < 4.8 and max(kawara_ys) > 20.0


def test_mokoshi_cantilever_locked(built):
    assert _mokoshi_cantilever_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.35, 0.0, 0.0)),
        ("kanawa_a", (0.0, 0.45, 0.0)),
        ("kanawa_a", (0.0, 0.0, 0.65)),
        ("kusabi", (0.0, 0.45, 0.0)),
        ("keta", (0.0, 0.45, 0.0)),
        ("kanawa_b", (0.35, 0.0, 0.0)),
        ("kanawa_b", (0.0, 0.55, 0.0)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
        ("masu", (0.0, 0.45, 0.0)),
    ],
)
def test_mokoshi_cantilever_damage_detected(built, role, delta):
    assert not _mokoshi_cantilever_locked(built, shift_role=role, delta=delta)
