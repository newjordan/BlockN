"""Structural verification and negative damage tests for Sensō-ji Kaminarimon Thunder Gate."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_asakusa_kaminarimon as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _chochin_yoke_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis load path of Kaminarimon central portal rainbow beam, saddle yoke, shackle & lantern crown."""
    sx, sy, sz = monument.CHOCHIN_YOKE_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "shachi_sen", "hoop", "black"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 2.8 or abs(c[2] - sz) > 1.05 or not (sy - 1.45 < c[1] < sy + 1.30):
            continue
        if role == "black" and mesh.bounds[1, 1] > sy - 0.10:
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "shachi_sen", "hoop", "black")):
        return False

    beam = parts["kanawa_a"][0]
    yoke = parts["kanawa_b"][0]
    pin = parts["shachi_sen"][0]
    crown = parts["black"][0]
    hoop_lo = np.min([b[0] for b in parts["hoop"]], axis=0)
    hoop_hi = np.max([b[1] for b in parts["hoop"]], axis=0)

    # 1. Cambered portal tie-beam spans squarely across both central portal columns (±2.35)
    beam_ok = (
        len(parts["hashira"]) == 2
        and beam[0, 0] < -2.40 and beam[1, 0] > 2.40
        and abs(0.5 * (beam[0, 2] + beam[1, 2]) - sz) < 0.08
    )

    # 2. Orthogonal notched saddle yoke straddles the rainbow beam & locked by twin kusabi wedges
    yoke_ok = (
        yoke[0, 2] < beam[0, 2] - 0.35
        and yoke[1, 2] > beam[1, 2] + 0.35
        and yoke[0, 1] < beam[1, 1] - 0.20
        and yoke[1, 1] > beam[1, 1] + 0.10
        and len(parts["kusabi"]) == 2
        and all(abs(0.5 * (w[0, 0] + w[1, 0]) - sx) < 0.08 for w in parts["kusabi"])
    )

    # 3. Vertical draw-pin locks rainbow beam -> saddle yoke -> forged shackle!
    pin_ok = (
        pin[0, 1] < beam[1, 1] - 0.40
        and pin[1, 1] > yoke[1, 1] + 0.15
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.06
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.06
    )

    # 4. Forged iron shackle embraces the saddle yoke at top and engages the giant Cho-chin lacquer collar below!
    shackle_ok = (
        hoop_hi[1] > yoke[1, 1] + 0.04
        and hoop_lo[1] < crown[1, 1] - 0.02
        and hoop_lo[1] > crown[0, 1] + 0.15
        and abs(0.5 * (hoop_lo[0] + hoop_hi[0]) - sx) < 0.08
        and abs(0.5 * (hoop_lo[2] + hoop_hi[2]) - sz) < 0.08
    )

    return bool(beam_ok and yoke_ok and pin_ok and shackle_ok)


def test_registered_and_watertight(built):
    assert "asakusa_kaminarimon" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("asakusa_kaminarimon") is monument.members
    assert len(built) > 4000
    assert all(m.is_volume for _, m in built)


def test_giant_chochin_lantern_guardians_and_nakamise(built):
    # Colossal ribbed crimson O-Chochin hangs centered in portal (x=0, z=0, radius ~1.48m, height > 2.8m!)
    ribs = [
        m for r, m in built
        if r == "vermilion" and abs(m.bounds.mean(0)[0]) < 0.15 and abs(m.bounds.mean(0)[2]) < 0.15
        and 1.5 < m.bounds.mean(0)[1] < 4.8 and (m.bounds[1, 0] - m.bounds[0, 0]) > 2.0
    ]
    assert len(ribs) == 12
    assert max(m.bounds[1, 0] - m.bounds[0, 0] for m in ribs) > 2.85

    # Twin Fujin (east, moss) & Raijin (west, bronze) guardian niches
    fujin_parts = [m for r, m in built if r == "moss" and m.bounds.mean(0)[0] > 3.5]
    raijin_parts = [m for r, m in built if r == "bronze" and m.bounds.mean(0)[0] < -3.5]
    assert len(fujin_parts) >= 3 and len(raijin_parts) >= 3

    # Flanking Nakamise shopping arcade stalls extending north past z = 14.5m!
    nakamise_roofs = [m for r, m in built if r == "kawara" and m.bounds[1, 2] > 14.5]
    assert len(nakamise_roofs) >= 10


def test_chochin_yoke_locked(built):
    assert _chochin_yoke_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.0, 0.40)),
        ("kanawa_a", (0.0, -0.55, 0.0)),
        ("kanawa_b", (0.0, 0.55, 0.0)),
        ("kanawa_b", (0.0, 0.0, 0.65)),
        ("kusabi", (0.40, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.70, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
        ("hoop", (0.0, 0.55, 0.0)),
        ("hoop", (0.35, 0.0, 0.0)),
        ("black", (0.0, -0.50, 0.0)),
    ],
)
def test_chochin_yoke_damage_detected(built, role, delta):
    assert not _chochin_yoke_locked(built, shift_role=role, delta=delta)
