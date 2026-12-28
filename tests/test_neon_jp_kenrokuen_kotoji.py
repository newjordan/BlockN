"""Structural verification and negative damage tests for Kenroku-en Kotoji-tōrō & Yukitsuri."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_kenrokuen_kotoji as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _yukitsuri_crown_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of Yukitsuri mast head, spreader cross-arms, wedges, rope ring, cap & apex pin."""
    sx, sy, sz = monument.YUKITSURI_MAST_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("shinbashira", "kanawa_a", "kanawa_b", "kusabi", "hoop", "ari_o", "tatami", "shachi_sen"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 1.35 or abs(c[2] - sz) > 1.35 or not (sy - 1.65 < c[1] < sy + 0.75):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("shinbashira", "kanawa_a", "kanawa_b", "kusabi", "hoop", "ari_o", "tatami", "shachi_sen")):
        return False

    mast = parts["shinbashira"][0]
    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    ring = parts["hoop"][0]
    cap = parts["tatami"][0]
    pin = parts["shachi_sen"][0]

    # 1. Crossed spreader arms pierce mast head orthogonally and locked by 4 kusabi wedges
    cross_ok = (
        ka[0, 0] < sx - 0.75 and ka[1, 0] > sx + 0.75
        and abs(0.5 * (ka[0, 2] + ka[1, 2]) - sz) < 0.06
        and kb[0, 2] < sz - 0.75 and kb[1, 2] > sz + 0.75
        and abs(0.5 * (kb[0, 0] + kb[1, 0]) - sx) < 0.06
        and ka[0, 1] < kb[1, 1] + 0.02 and ka[1, 1] < ring[0, 1]
        and len(parts["kusabi"]) == 4
        and all(w[0, 1] < ka[1, 1] + 0.05 and w[1, 1] > kb[0, 1] - 0.05 for w in parts["kusabi"])
    )

    # 2. Circular rope-distribution ring embraces mast cleanly & all 12 radial ropes anchor at the ring!
    ring_ok = (
        abs(0.5 * (ring[0, 0] + ring[1, 0]) - sx) < 0.06
        and abs(0.5 * (ring[0, 2] + ring[1, 2]) - sz) < 0.06
        and ring[0, 1] < mast[1, 1] - 0.30
        and len(parts["ari_o"]) == 12
        and all(r[1, 1] >= ring[0, 1] - 0.04 and r[1, 1] <= ring[1, 1] + 0.08 for r in parts["ari_o"])
    )

    # 3. Warabochi straw cap & vertical shachi-sen apex pin lock spreader cross -> ring -> crown cap!
    pin_ok = (
        pin[0, 1] < kb[0, 1] - 0.02
        and pin[1, 1] > cap[1, 1] + 0.12
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.05
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.05
        and abs(0.5 * (cap[0, 0] + cap[1, 0]) - sx) < 0.06
    )

    return bool(cross_ok and ring_ok and pin_ok)


def test_registered_and_watertight(built):
    assert "kenrokuen_kotoji" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("kenrokuen_kotoji") is monument.members
    assert len(built) > 3500
    assert all(m.is_volume for _, m in built)


def test_kotoji_lantern_yukitsuri_ropes_and_tea_hearth(built):
    # Iconic 24 full-length conical Yukitsuri snow-guard ropes fanning around the Karasaki pine!
    ropes = [m for r, m in built if r == "approach"]
    assert len(ropes) == 24

    # Asymmetric Kotoji-toro stone lantern straddling water's edge at (-1.75, -3.15)
    lantern_box = [m for r, m in built if r == "lantern"]
    assert len(lantern_box) == 1
    assert abs(lantern_box[0].bounds.mean(0)[0] - (-1.75)) < 0.15

    # Cast-iron Chagama tea kettle seated inside Uchihashi-tei pavilion (x ≈ 5.6, z ≈ 3.7)
    kettles = [m for r, m in built if r == "bronze"]
    assert len(kettles) == 1


def test_yukitsuri_crown_locked(built):
    assert _yukitsuri_crown_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.0, 0.35)),
        ("kanawa_a", (0.0, 0.55, 0.0)),
        ("kanawa_b", (0.35, 0.0, 0.0)),
        ("kusabi", (0.0, 0.55, 0.0)),
        ("hoop", (0.35, 0.0, 0.0)),
        ("hoop", (0.0, 0.0, 0.35)),
        ("ari_o", (0.0, 0.45, 0.0)),
        ("tatami", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.30, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.30)),
    ],
)
def test_yukitsuri_crown_damage_detected(built, role, delta):
    assert not _yukitsuri_crown_locked(built, shift_role=role, delta=delta)
