"""Structural verification and negative damage tests for Hikone Castle Gabled Keep."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_hikone_tenshu as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _karahafu_katomado_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of Tier-2 Katomado jambs, cusped header, purlin, undulating Karahafu ribs & apex pin."""
    sx, sy, sz = monument.KATOU_KARAHAFU_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "ari_o", "ari_me", "shachi_sen"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 1.85 or abs(c[2] - sz) > 0.40 or not (sy - 1.75 < c[1] < sy + 1.85):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "ari_o", "ari_me", "shachi_sen")):
        return False

    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    ao = parts["ari_o"][0]
    am = parts["ari_me"][0]
    pin = parts["shachi_sen"][0]

    # 1. Cusped Katomado header spans cleanly across both vertical jamb posts and seats under eaves purlin
    posts_ok = len(parts["hashira"]) == 2 and all(
        ka[0, 0] < p[0, 0] and p[1, 0] < ka[1, 0] and p[1, 1] > kb[0, 1] + 0.02
        for p in parts["hashira"]
    )

    # 2. Twin undulating S-curve Karahafu halves meet squarely at apex (x=0) aligned in Y & Z
    kara_ok = (
        abs(ao[1, 0] - sx) < 0.06
        and abs(am[0, 0] - sx) < 0.06
        and abs(ao[1, 1] - am[1, 1]) < 0.08
        and min(ao[1, 2], am[1, 2]) - max(ao[0, 2], am[0, 2]) > 0.20
        and ao[0, 1] <= kb[1, 1] + 0.02
    )

    # 3. Vertical apex lock-pin pierces cusped header -> eaves purlin -> Karahafu apex!
    pin_ok = (
        pin[0, 1] < ka[1, 1] - 0.14
        and pin[1, 1] > ao[1, 1] + 0.04
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.06
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.06
    )

    # 4. Twin kusabi wedges seated squarely at jamb-head / purlin face
    kus_ok = len(parts["kusabi"]) == 2 and all(
        w[0, 1] < kb[1, 1] and w[1, 1] > kb[0, 1] and abs(w[1, 2] - kb[0, 2]) < 0.08
        for w in parts["kusabi"]
    )

    return bool(posts_ok and kara_ok and pin_ok and kus_ok)


def test_registered_and_watertight(built):
    assert "hikone_tenshu" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("hikone_tenshu") is monument.members
    assert len(built) > 7000
    assert all(m.is_volume for _, m in built)


def test_rokabashi_bridge_shinbashira_and_shachihoko(built):
    # Elevated Rokabashi corridor bridge spans x in [-12.5, -7.0] clear above the dry moat floor (y > 5.2)!
    bridge_planks = [
        m for r, m in built
        if r == "board" and -12.5 < m.bounds.mean(0)[0] < -6.9 and m.bounds[0, 1] > 5.5
    ]
    assert len(bridge_planks) == 14

    # Four towering central shinbashira structural masts inside the keep
    masts = [m for r, m in built if r == "shinbashira"]
    assert len(masts) == 4

    # Twin golden Shachihoko finials crowning the top watchtower ridge above y = 23m
    shachi = [m for r, m in built if r == "shachi" and m.bounds[1, 1] > 23.0]
    assert len(shachi) >= 2


def test_karahafu_katomado_locked(built):
    assert _karahafu_katomado_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.55, 0.0, 0.0)),
        ("kanawa_b", (0.0, 0.45, 0.0)),
        ("ari_o", (-0.40, 0.0, 0.0)),
        ("ari_me", (0.40, 0.0, 0.0)),
        ("ari_o", (0.0, 0.45, 0.0)),
        ("ari_me", (0.0, 0.0, 0.40)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
        ("kusabi", (0.0, 0.0, -0.45)),
    ],
)
def test_karahafu_katomado_damage_detected(built, role, delta):
    assert not _karahafu_katomado_locked(built, shift_role=role, delta=delta)
