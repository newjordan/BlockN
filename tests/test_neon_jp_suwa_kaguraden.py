"""Structural verification and negative damage tests for Grand Shrine Kaguraden & Ō-Shimenawa."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_suwa_kaguraden as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _shimenawa_lintel_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of kanawa-tsugi porch lintel, shachi-sen key, king-strut, wedges & iron hangers."""
    sx, sy, sz = monument.SHIMENAWA_PORCH_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("kanawa_a", "kanawa_b", "shachi_sen", "king", "kusabi", "hoop"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 2.4 or abs(c[2] - sz) > 0.9 or not (sy - 0.8 < c[1] < sy + 1.4):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("kanawa_a", "kanawa_b", "shachi_sen", "king", "kusabi", "hoop")):
        return False

    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    key = parts["shachi_sen"][0]
    king = parts["king"][0]
    hoop_lo = np.min([b[0] for b in parts["hoop"]], axis=0)
    hoop_hi = np.max([b[1] for b in parts["hoop"]], axis=0)

    # 1. Authentic kanawa-tsugi scarf overlap across x=0 aligned tightly in X, Y & Z
    scarf_ok = (
        min(ka[1, 0], kb[1, 0]) - max(ka[0, 0], kb[0, 0]) > 0.90
        and abs(0.5 * (ka[1, 0] + kb[0, 0]) - sx) < 0.12
        and min(ka[1, 1], kb[1, 1]) - max(ka[0, 1], kb[0, 1]) > 0.30
        and min(ka[1, 2], kb[1, 2]) - max(ka[0, 2], kb[0, 2]) > 0.30
    )

    # 2. Shachi-sen locking key pierces squarely through the kanawa-tsugi center across Z!
    key_ok = (
        key[0, 2] < ka[0, 2] - 0.02
        and key[1, 2] > ka[1, 2] + 0.02
        and abs(0.5 * (key[0, 0] + key[1, 0]) - sx) < 0.06
        and key[0, 1] > ka[0, 1] + 0.04 and key[1, 1] < ka[1, 1] - 0.04
    )

    # 3. King-strut, kusabi wedges & forged iron suspension hangers engage the lintel cleanly
    hangers_ok = (
        king[0, 1] <= ka[1, 1] + 0.02
        and abs(0.5 * (king[0, 0] + king[1, 0]) - sx) < 0.06
        and len(parts["kusabi"]) == 2
        and all(w[0, 1] <= ka[1, 1] + 0.04 for w in parts["kusabi"])
        and hoop_hi[1] > ka[1, 1] + 0.04
        and hoop_lo[1] < ka[0, 1] - 0.30
        and abs(0.5 * (hoop_lo[2] + hoop_hi[2]) - sz) < 0.08
    )

    return bool(scarf_ok and key_ok and hangers_ok)


def test_registered_and_watertight(built):
    assert "suwa_kaguraden" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("suwa_kaguraden") is monument.members
    assert len(built) > 4500
    assert all(m.is_volume for _, m in built)


def test_colossal_shimenawa_rope_shide_and_drums(built):
    # Colossal braided O-Shimenawa spans > 12.0 meters across the front porch (z ≈ -5.65)!
    rope_coils = [m for r, m in built if r == "tatami" and abs(m.bounds.mean(0)[2] - (-5.65)) < 0.25]
    assert len(rope_coils) >= 25
    rope_span = max(m.bounds[1, 0] for m in rope_coils) - min(m.bounds[0, 0] for m in rope_coils)
    assert rope_span > 12.2

    # Crisp white zigzag Shide pendants hanging from the O-Shimenawa
    shide = [m for r, m in built if r == "white_lacquer" and m.bounds[1, 1] < 4.5]
    assert len(shide) >= 20

    # Sweeping verdigris copper roof above y = 6.2m
    copper = [m for r, m in built if r == "copper"]
    assert len(copper) > 1200


def test_shimenawa_lintel_locked(built):
    assert _shimenawa_lintel_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (-0.65, 0.0, 0.0)),
        ("kanawa_b", (0.65, 0.0, 0.0)),
        ("kanawa_a", (0.0, 0.45, 0.0)),
        ("kanawa_b", (0.0, 0.0, 0.45)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.45, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.45)),
        ("king", (0.45, 0.0, 0.0)),
        ("kusabi", (0.0, 0.45, 0.0)),
        ("hoop", (0.0, 0.55, 0.0)),
        ("hoop", (0.0, 0.0, 0.40)),
    ],
)
def test_shimenawa_lintel_damage_detected(built, role, delta):
    assert not _shimenawa_lintel_locked(built, shift_role=role, delta=delta)
