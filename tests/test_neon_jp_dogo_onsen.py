"""Structural verification and negative damage tests for Dōgo Onsen Honkan Bathhouse."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_dogo_onsen as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _shinrokaku_drum_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of Shinrokaku cross-lapped sills, corner posts, overhead yoke, pin & hanging drum."""
    sx, sy, sz = monument.SHINROKAKU_DRUM_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("kanawa_a", "kanawa_b", "hashira", "kusabi", "ari_o", "shachi_sen", "hoop", "dark_wood"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 1.60 or abs(c[2] - sz) > 1.60 or not (sy - 0.25 < c[1] < sy + 2.50):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("kanawa_a", "kanawa_b", "hashira", "kusabi", "ari_o", "shachi_sen", "hoop", "dark_wood")):
        return False

    yoke = parts["ari_o"][0]
    pin = parts["shachi_sen"][0]
    drum = parts["dark_wood"][0]
    hoop_lo = np.min([b[0] for b in parts["hoop"]], axis=0)
    hoop_hi = np.max([b[1] for b in parts["hoop"]], axis=0)

    # 1. Cross-lapped base sill pairs overlap vertically & lock all 4 corner posts
    sills_ok = (
        len(parts["kanawa_a"]) == 2
        and len(parts["kanawa_b"]) == 2
        and len(parts["hashira"]) == 4
        and len(parts["kusabi"]) == 4
        and min(parts["kanawa_a"][0][1, 1], parts["kanawa_b"][0][1, 1])
        - max(parts["kanawa_a"][0][0, 1], parts["kanawa_b"][0][0, 1]) > 0.10
    )

    # 2. Overhead drum suspension yoke bridges across the corner posts and is locked by vertical shachi-sen pin
    yoke_ok = (
        yoke[0, 0] < -1.20 and yoke[1, 0] > 1.20
        and abs(0.5 * (yoke[0, 2] + yoke[1, 2]) - sz) < 0.08
        and pin[0, 1] < yoke[0, 1] - 0.10
        and pin[1, 1] > yoke[1, 1] + 0.20
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.06
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.06
    )

    # 3. Forged iron hanger straps bridge from overhead yoke cleanly down into the Meiji Toki-daiko drum!
    drum_ok = (
        hoop_hi[1] > yoke[1, 1]
        and hoop_lo[1] < drum[1, 1] - 0.35
        and hoop_lo[1] > drum[0, 1] + 0.25
        and abs(0.5 * (drum[0, 0] + drum[1, 0]) - sx) < 0.08
        and abs(0.5 * (drum[0, 2] + drum[1, 2]) - sz) < 0.08
    )

    return bool(sills_ok and yoke_ok and drum_ok)


def test_registered_and_watertight(built):
    assert "dogo_onsen" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("dogo_onsen") is monument.members
    assert len(built) > 5500
    assert all(m.is_volume for _, m in built)


def test_kami_no_yu_bath_shirasagi_heron_and_noren(built):
    # Sunken thermal bath pool (water) + central granite Yugama spring column inside ground floor!
    baths = [m for r, m in built if r == "water"]
    assert len(baths) == 1
    assert baths[0].bounds[1, 0] - baths[0].bounds[0, 0] > 8.0

    # Four crimson bathhouse Noren panels hanging beneath the front Karahafu porch (z ≈ -6.96)
    noren = [m for r, m in built if r == "vermilion" and m.bounds.mean(0)[2] < -6.5]
    assert len(noren) == 4

    # Sculpted white Shirasagi heron crowning the Shinrokaku roof summit above y = 17.0m!
    heron_white = [m for r, m in built if r == "white_lacquer" and m.bounds[1, 1] > 17.0]
    assert len(heron_white) >= 2


def test_shinrokaku_drum_locked(built):
    assert _shinrokaku_drum_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.35, 0.0)),
        ("kanawa_b", (0.0, -0.35, 0.0)),
        ("ari_o", (0.0, 0.55, 0.0)),
        ("ari_o", (0.0, 0.0, 0.40)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
        ("hoop", (0.0, 0.65, 0.0)),
        ("dark_wood", (0.45, 0.0, 0.0)),
        ("dark_wood", (0.0, -0.65, 0.0)),
    ],
)
def test_shinrokaku_drum_damage_detected(built, role, delta):
    assert not _shinrokaku_drum_locked(built, shift_role=role, delta=delta)
