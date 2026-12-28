"""Structural verification and negative damage tests for Mitokusan Nageire-dō Cliff Sanctuary."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_mitokusan_nageiredo as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _nageire_stilt_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of cliff socket stilt, crossed nuki ties, wedges, cantilevered outrigger & cap-pin."""
    sx, sy, sz = monument.NAGEIRE_STILT_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "ari_o", "keta", "shachi_sen"):
            continue
        c = mesh.bounds.mean(0)
        if not (sx - 0.65 < c[0] < sx + 1.55 and sz - 1.15 < c[2] < sz + 1.55 and 2.2 < c[1] < sy + 0.30):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "ari_o", "keta", "shachi_sen")):
        return False

    stilt = parts["hashira"][0]
    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    outr = parts["ari_o"][0]
    sill = parts["keta"][0]
    pin = parts["shachi_sen"][0]

    # 1. Orthogonal cliff-brace nuki ties pierce cleanly through the stilt & locked by twin kusabi wedges
    braces_ok = (
        ka[0, 0] < stilt[0, 0] - 0.25 and ka[1, 0] > stilt[1, 0] + 0.85
        and abs(0.5 * (ka[0, 2] + ka[1, 2]) - sz) < 0.06
        and kb[0, 2] < stilt[0, 2] - 0.20 and kb[1, 2] > stilt[1, 2] + 0.85
        and abs(0.5 * (kb[0, 0] + kb[1, 0]) - sx) < 0.06
        and len(parts["kusabi"]) == 2
        and all(w[0, 1] < ka[1, 1] + 0.06 and w[1, 1] > kb[0, 1] - 0.06 for w in parts["kusabi"])
    )

    # 2. Cantilevered veranda outrigger projects boldly out over the abyss (-Z) & laps orthogonally with front sill
    outr_ok = (
        outr[0, 2] < sz - 0.90 and outr[1, 2] > sz + 1.00
        and abs(0.5 * (outr[0, 0] + outr[1, 0]) - sx) < 0.06
        and min(outr[1, 1], sill[1, 1]) - max(outr[0, 1], sill[0, 1]) > 0.14
        and abs(0.5 * (sill[0, 2] + sill[1, 2]) - sz) < 0.06
    )

    # 3. Vertical hardwood shachi-sen pin locks stilt head -> outrigger -> front eaves sill!
    pin_ok = (
        pin[0, 1] < stilt[1, 1] - 0.25
        and pin[1, 1] > sill[1, 1] + 0.10
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.05
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.05
    )

    return bool(braces_ok and outr_ok and pin_ok)


def test_registered_and_watertight(built):
    assert "mitokusan_nageiredo" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("mitokusan_nageiredo") is monument.members
    assert len(built) > 3500
    assert all(m.is_volume for _, m in built)


def test_overhanging_cliff_cavern_cantilevered_aiso_and_zao(built):
    # Overhanging volcanic rock cavern brow arches cleanly ABOVE the sanctuary roof (y > 14.0m, z < 1.0)!
    brow_stones = [
        m for r, m in built
        if r in ("ishi", "cellar") and m.bounds[0, 1] > 13.5 and m.bounds[0, 2] < 0.5
    ]
    assert len(brow_stones) >= 20

    # Unsupported east cantilevered Aiso wing extends past x = +5.0m at y = 6.15 with ZERO stilt at x > 4.0!
    east_deck = [m for r, m in built if r == "board" and m.bounds[1, 0] > 5.0]
    east_stilts = [m for r, m in built if r == "stilt" and m.bounds.mean(0)[0] > 4.0]
    assert len(east_deck) >= 1 and len(east_stilts) == 0

    # Golden Zao Gongen statue seated inside the elevated cave sanctuary (y > 6.5m)
    zao_gold = [m for r, m in built if r == "gold" and 6.5 < m.bounds.mean(0)[1] < 9.5 and abs(m.bounds.mean(0)[0]) < 1.0]
    assert len(zao_gold) >= 3


def test_nageire_stilt_locked(built):
    assert _nageire_stilt_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.0, 0.35)),
        ("kanawa_a", (0.95, 0.0, 0.0)),
        ("kanawa_b", (0.35, 0.0, 0.0)),
        ("kanawa_b", (0.0, 0.0, 0.95)),
        ("kusabi", (0.0, 0.65, 0.0)),
        ("ari_o", (0.35, 0.0, 0.0)),
        ("ari_o", (0.0, 0.45, 0.0)),
        ("keta", (0.0, 0.45, 0.0)),
        ("keta", (0.0, 0.0, 0.35)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.30, 0.0, 0.0)),
    ],
)
def test_nageire_stilt_damage_detected(built, role, delta):
    assert not _nageire_stilt_locked(built, shift_role=role, delta=delta)
