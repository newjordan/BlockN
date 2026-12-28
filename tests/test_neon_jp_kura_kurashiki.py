"""Structural verification and negative damage tests for Kurashiki Bikan Merchant Kura."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_kura_kurashiki as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _koya_truss_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis load path & tenon lock of heavy Edo Koya-gumi queen-post roof truss."""
    sx, sy, sz = monument.KOYA_TRUSS_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("kanawa_a", "kanawa_b", "ari_o", "kusabi", "king", "shachi_sen", "spine"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 1.2 or abs(c[2] - sz) > 3.2 or not (sy - 0.5 < c[1] < sy + 3.4):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("kanawa_a", "kanawa_b", "ari_o", "kusabi", "king", "shachi_sen", "spine")):
        return False

    tie = parts["kanawa_a"][0]
    collar = parts["ari_o"][0]
    king = parts["king"][0]
    pin = parts["shachi_sen"][0]
    spine = parts["spine"][0]

    # 1. Twin queen-posts seat onto cambered tie-beam and carry the upper collar-beam
    qp_ok = len(parts["kanawa_b"]) == 2 and all(
        qp[0, 1] < tie[1, 1] - 0.04
        and qp[1, 1] > collar[0, 1] + 0.20
        and abs(0.5 * (qp[0, 0] + qp[1, 0]) - sx) < 0.08
        and collar[0, 2] < qp[0, 2] and qp[1, 2] < collar[1, 2]
        for qp in parts["kanawa_b"]
    )

    # 2. Tapered kusabi wedges engaged cleanly at both queen-post / collar-beam joints
    kus_ok = len(parts["kusabi"]) == 2 and all(
        w[0, 1] >= collar[0, 1] and w[1, 1] <= collar[1, 1] and abs(0.5 * (w[0, 0] + w[1, 0]) - sx) < 0.08
        for w in parts["kusabi"]
    )

    # 3. King-post bridges collar-beam to ridge purlin on centerline
    king_ok = (
        king[0, 1] < collar[1, 1] - 0.02
        and king[1, 1] > spine[0, 1] + 0.02
        and abs(0.5 * (king[0, 0] + king[1, 0]) - sx) < 0.08
        and abs(0.5 * (king[0, 2] + king[1, 2]) - sz) < 0.08
    )

    # 4. Vertical shachi-sen draw-pin locks collar-beam -> king-post -> ridge purlin!
    pin_ok = (
        pin[0, 1] < collar[0, 1] - 0.04
        and pin[1, 1] > spine[0, 1] + 0.12
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.06
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.06
        and abs(0.5 * (tie[0, 0] + tie[1, 0]) - sx) < 0.08
        and abs(0.5 * (collar[0, 0] + collar[1, 0]) - sx) < 0.08
        and abs(0.5 * (spine[0, 2] + spine[1, 2]) - sz) < 0.08
    )

    return bool(qp_ok and kus_ok and king_ok and pin_ok)


def test_registered_and_watertight(built):
    assert "kura_kurashiki" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("kura_kurashiki") is monument.members
    assert len(built) > 3500
    assert all(m.is_volume for _, m in built)


def test_namako_kabe_canal_boat_and_bridge(built):
    # Rich namako-kabe charcoal tiles on lower storehouse facade
    char_tiles = [m for r, m in built if r == "char"]
    assert len(char_tiles) >= 180

    # Navigable canal water & arched Naka-bashi bridge rising > 0.7m above quay level
    waters = [m for r, m in built if r == "water"]
    assert len(waters) >= 1
    bridge_treads = [
        m for r, m in built
        if r == "tread" and m.bounds.mean(0)[0] > 5.0 and m.bounds.mean(0)[2] < -2.6
    ]
    assert len(bridge_treads) == 12
    assert max(m.bounds[1, 1] for m in bridge_treads) > monument.Y_QUAY + 0.85

    # Moored wooden canal boat floating near y = 0.0..0.5 in the canal
    boat_planks = [
        m for r, m in built
        if r == "board" and m.bounds.mean(0)[2] < -3.8 and m.bounds[1, 1] < 0.6
    ]
    assert len(boat_planks) >= 3


def test_koya_truss_locked(built):
    assert _koya_truss_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.40, 0.0, 0.0)),
        ("kanawa_a", (0.0, -0.45, 0.0)),
        ("kanawa_b", (0.40, 0.0, 0.0)),
        ("kanawa_b", (0.0, 0.60, 0.0)),
        ("ari_o", (0.40, 0.0, 0.0)),
        ("ari_o", (0.0, 0.45, 0.0)),
        ("kusabi", (0.35, 0.0, 0.0)),
        ("king", (0.35, 0.0, 0.0)),
        ("king", (0.0, 0.0, 0.35)),
        ("shachi_sen", (0.0, 0.55, 0.0)),
        ("spine", (0.0, 0.55, 0.0)),
    ],
)
def test_koya_truss_damage_detected(built, role, delta):
    assert not _koya_truss_locked(built, shift_role=role, delta=delta)
