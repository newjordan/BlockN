"""Structural verification and negative damage tests for Sumiyoshi Taisha Grand Shrine."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_sumiyoshi_taisha as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _sumiyoshi_apex_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of Sumiyoshi ridge king-post, straight barge rafters, spine, crossed chigi & pin."""
    sx, sy, sz = monument.SUMIYOSHI_RIDGE_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kanawa_b", "spine", "ari_o", "ari_me", "kusabi", "shachi_sen"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 2.2 or not (sz - 0.7 < c[2] < sz + 1.65) or not (sy - 2.2 < c[1] < sy + 1.9):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kanawa_b", "spine", "ari_o", "ari_me", "kusabi", "shachi_sen")):
        return False

    post = parts["hashira"][0]
    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    spine = parts["spine"][0]
    ao = parts["ari_o"][0]
    am = parts["ari_me"][0]
    wed = parts["kusabi"][0]
    pin = parts["shachi_sen"][0]

    # 1. Twin straight barge rafters miter cleanly at apex (x=0) over king-post & ridge spine
    miter_ok = (
        ka[1, 0] > -0.02
        and kb[0, 0] < 0.02
        and abs(ka[1, 1] - kb[1, 1]) < 0.08
        and post[1, 1] > spine[0, 1] + 0.04
        and abs(0.5 * (spine[0, 0] + spine[1, 0]) - sx) < 0.08
    )

    # 2. Crossed chigi horns (ari_o, ari_me) half-lap cleanly across the ridge centerline at z = sz
    chigi_ok = (
        ao[0, 0] < -0.9 and ao[1, 0] > 1.2
        and am[0, 0] < -1.2 and am[1, 0] > 0.9
        and abs(0.5 * (ao[0, 1] + ao[1, 1]) - 0.5 * (am[0, 1] + am[1, 1])) < 0.12
        and min(ao[1, 2], am[1, 2]) - max(ao[0, 2], am[0, 2]) > 0.01
    )

    # 3. Vertical shachi-sen pin & kusabi ridge collar lock king-post -> ridge -> crossed chigi!
    pin_ok = (
        pin[0, 1] < post[1, 1] - 0.25
        and pin[1, 1] > wed[1, 1] + 0.18
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.06
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.06
        and wed[0, 1] >= spine[1, 1] - 0.06
        and abs(0.5 * (wed[0, 0] + wed[1, 0]) - sx) < 0.08
    )

    return bool(miter_ok and chigi_ok and pin_ok)


def test_registered_and_watertight(built):
    assert "sumiyoshi_taisha" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("sumiyoshi_taisha") is monument.members
    assert len(built) > 3000
    assert all(m.is_volume for _, m in built)


def test_taiko_bashi_drum_bridge_and_five_katsuogi(built):
    # High-arched Taiko-bashi drum bridge rises > 3.2m over the reflection pond (z in [-13, -4])
    bridge_treads = [
        m for r, m in built
        if r == "tread" and -13.0 < m.bounds.mean(0)[2] < -4.0
    ]
    assert len(bridge_treads) == 18
    assert max(m.bounds[1, 1] for m in bridge_treads) > 3.40

    # Five golden horizontal katsuogi ridge billets crowning the straight Sumiyoshi ridge!
    katsuogi = [
        m for r, m in built
        if r == "gold" and m.bounds[0, 1] > monument.Y_RIDGE + 0.25 and (m.bounds[1, 0] - m.bounds[0, 0]) > 1.5
    ]
    assert len(katsuogi) == 5


def test_sumiyoshi_apex_locked(built):
    assert _sumiyoshi_apex_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (-0.45, 0.0, 0.0)),
        ("kanawa_b", (0.45, 0.0, 0.0)),
        ("kanawa_a", (0.0, 0.45, 0.0)),
        ("spine", (0.45, 0.0, 0.0)),
        ("ari_o", (0.0, 0.45, 0.0)),
        ("ari_me", (0.0, 0.0, 0.45)),
        ("kusabi", (0.45, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
    ],
)
def test_sumiyoshi_apex_damage_detected(built, role, delta):
    assert not _sumiyoshi_apex_locked(built, shift_role=role, delta=delta)
