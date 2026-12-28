"""Structural verification and negative damage tests for Ryōan-ji Hōjō & 15-Stone Karesansui Garden."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_ryoanji_karesansui as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _engawa_shikii_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of veranda stilt, obiki girder, engawa outrigger, kusabi, peg, track sill & shoji."""
    sx, sy, sz = monument.ENGAWA_SHIKII_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "shachi_sen", "ari_o", "shoji"):
            continue
        c = mesh.bounds.mean(0)
        if not (sx - 1.45 < c[0] < sx + 1.45 and sz - 1.35 < c[2] < sz + 1.05 and 0.1 < c[1] < sy + 1.7):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "shachi_sen", "ari_o", "shoji")):
        return False

    stilt = parts["hashira"][0]
    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    wed = parts["kusabi"][0]
    pin = parts["shachi_sen"][0]
    track = parts["ari_o"][0]
    shoji = parts["shoji"][0]

    # 1. Orthogonal watari-ago saddle lap between front Obiki (kanawa_a) and cantilevered Engawa beam (kanawa_b)
    lap_ok = (
        min(ka[1, 1], kb[1, 1]) - max(ka[0, 1], kb[0, 1]) > 0.12
        and abs(0.5 * (ka[0, 2] + ka[1, 2]) - sz) < 0.06
        and abs(0.5 * (kb[0, 0] + kb[1, 0]) - sx) < 0.06
        and wed[0, 0] <= stilt[1, 0] + 0.04 and wed[1, 0] > stilt[1, 0] + 0.08
    )

    # 2. Vertical shachi-sen peg locks stilt -> kanawa_a -> kanawa_b -> grooved Shikii track sill!
    pin_ok = (
        pin[0, 1] < stilt[1, 1] - 0.15
        and pin[1, 1] > track[1, 1] + 0.02
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.05
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.05
    )

    # 3. Translucent Shoji sliding screen panel rides squarely inside the grooved Shikii track!
    shoji_in_groove = (
        shoji[0, 1] >= track[0, 1] + 0.04
        and shoji[0, 1] <= track[1, 1] - 0.02
        and shoji[0, 2] > track[0, 2] + 0.04
        and shoji[1, 2] < track[1, 2] - 0.04
    )

    return bool(lap_ok and pin_ok and shoji_in_groove)


def test_registered_and_watertight(built):
    assert "ryoanji_karesansui" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("ryoanji_karesansui") is monument.members
    assert len(built) > 4500
    assert all(m.is_volume for _, m in built)


def test_exact_fifteen_stones_five_clusters_and_aburadobei(built):
    # Exact historical 15 sculpted stones inside the Karesansui rock garden (z in [-8.2, 0.5])!
    rocks = [
        m for r, m in built
        if r == "ishi" and -8.2 < m.bounds.mean(0)[2] < 0.5 and -11.5 < m.bounds.mean(0)[0] < 11.5
    ]
    assert len(rocks) == 15

    # Exact 5 emerald moss island pads beneath the 5 + 2 + 3 + 2 + 3 rock clusters!
    moss_islands = [
        m for r, m in built
        if r == "moss" and -8.2 < m.bounds.mean(0)[2] < 0.5 and m.bounds[1, 1] < 0.25
    ]
    assert len(moss_islands) == 5

    # Crisp raked white-gravel wave furrows across the garden
    furrows = [m for r, m in built if r == "white_lacquer" and m.bounds[1, 1] < 0.15]
    assert len(furrows) >= 30


def test_engawa_shikii_locked(built):
    assert _engawa_shikii_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.35, 0.0)),
        ("kanawa_a", (0.0, 0.0, 0.35)),
        ("kanawa_b", (0.35, 0.0, 0.0)),
        ("kanawa_b", (0.0, -0.35, 0.0)),
        ("kusabi", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.55, 0.0)),
        ("shachi_sen", (0.30, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.30)),
        ("ari_o", (0.0, 0.35, 0.0)),
        ("shoji", (0.0, 0.35, 0.0)),
        ("shoji", (0.0, 0.0, -0.35)),
    ],
)
def test_engawa_shikii_damage_detected(built, role, delta):
    assert not _engawa_shikii_locked(built, shift_role=role, delta=delta)
