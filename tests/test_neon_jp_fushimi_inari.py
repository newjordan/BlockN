"""Structural verification and negative damage tests for Fushimi Inari-taisha & Senbon Torii."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_fushimi_inari as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _myojin_torii_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of Myojin-torii pillars, nuki tie, kusabi wedges, shimaki, kasagi & tenon pins."""
    sx, sy, sz = monument.MYOJIN_TORII_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kusabi", "king", "kanawa_b", "ari_o", "shachi_sen"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 2.15 or abs(c[2] - sz) > 0.45 or not (sy - 3.9 < c[1] < sy + 0.7):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kusabi", "king", "kanawa_b", "ari_o", "shachi_sen")):
        return False

    nuki = parts["kanawa_a"][0]
    king = parts["king"][0]
    shim = parts["kanawa_b"][0]
    kasa = parts["ari_o"][0]

    # 1. Horizontal nuki pierces both pillars & projects beyond them; kusabi wedges lock both pillar mortises
    nuki_ok = (
        len(parts["hashira"]) == 2
        and len(parts["kusabi"]) == 2
        and all(
            nuki[0, 0] < p[0, 0] - 0.35
            and nuki[1, 0] > p[1, 0] + 0.35
            and abs(0.5 * (nuki[0, 2] + nuki[1, 2]) - sz) < 0.06
            for p in parts["hashira"]
        )
        and all(
            w[0, 1] < nuki[1, 1] and w[1, 1] > nuki[0, 1] and abs(0.5 * (w[0, 2] + w[1, 2]) - sz) < 0.08
            for w in parts["kusabi"]
        )
    )

    # 2. Central gakuzuka strut (king) bridges nuki tie cleanly up to curved shimaki lintel
    king_ok = (
        king[0, 1] < nuki[1, 1] - 0.01
        and king[1, 1] > shim[0, 1] + 0.04
        and abs(0.5 * (king[0, 0] + king[1, 0]) - sx) < 0.06
    )

    # 3. Curved kasagi cap seats cleanly atop shimaki lintel, locked by BOTH vertical hardwood shachi-sen tenon pins!
    pins_ok = (
        len(parts["shachi_sen"]) == 2
        and abs(kasa[0, 1] - (shim[0, 1] + 0.20)) < 0.08
        and abs(0.5 * (kasa[0, 2] + kasa[1, 2]) - sz) < 0.08
        and all(
            pin[0, 1] < shim[0, 1] - 0.20
            and pin[1, 1] > kasa[0, 1] + 0.25
            and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.06
            for pin in parts["shachi_sen"]
        )
    )

    return bool(nuki_ok and king_ok and pins_ok)


def test_registered_and_watertight(built):
    assert "fushimi_inari" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("fushimi_inari") is monument.members
    assert len(built) > 3500
    assert all(m.is_volume for _, m in built)


def test_twin_senbon_torii_tunnels_and_kitsune(built):
    # Twin parallel ascending tunnels of 63+ compact vermilion Torii gates climbing Mount Inari (z = 1.4 .. 17.5)!
    tunnel_caps = [
        m for r, m in built
        if r == "black" and m.bounds.mean(0)[2] > 1.2 and (m.bounds[1, 0] - m.bounds[0, 0]) > 3.0
    ]
    assert len(tunnel_caps) == 63
    # Verify genuine uphill mountain ascent (> 3.4m climb from front to back!)
    y_front = min(m.bounds[1, 1] for m in tunnel_caps)
    y_back = max(m.bounds[1, 1] for m in tunnel_caps)
    assert y_back - y_front > 3.4

    # Twin Kitsune fox messengers flanking the front stairs at z ≈ -8.85 (holding golden key & jewel)
    fox_bibs = [m for r, m in built if r == "vermilion" and m.bounds.mean(0)[2] < -8.0]
    assert len(fox_bibs) == 2


def test_myojin_torii_locked(built):
    assert _myojin_torii_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.45, 0.0)),
        ("kanawa_a", (0.0, 0.0, 0.35)),
        ("kusabi", (0.0, 0.45, 0.0)),
        ("kusabi", (0.0, 0.0, 0.35)),
        ("king", (0.45, 0.0, 0.0)),
        ("king", (0.0, 0.45, 0.0)),
        ("kanawa_b", (0.0, 0.45, 0.0)),
        ("ari_o", (0.0, 0.45, 0.0)),
        ("ari_o", (0.0, 0.0, 0.35)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
    ],
)
def test_myojin_torii_damage_detected(built, role, delta):
    assert not _myojin_torii_locked(built, shift_role=role, delta=delta)
