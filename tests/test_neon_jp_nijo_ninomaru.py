"""Structural verification and negative damage tests for Nijō Castle Ninomaru Palace."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_nijo_ninomaru as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _uguisu_bari_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis mechanical engagement of Uguisu-bari sleeper, joists, iron V-clamps, chirp-nails & floorboards."""
    sx, sy, sz = monument.UGUISU_BARI_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "hoop", "shachi_sen", "board"):
            continue
        c = mesh.bounds.mean(0)
        if not (sx - 1.35 < c[0] < sx + 1.35 and sz - 1.05 < c[2] < sz + 1.05 and 0.1 < c[1] < sy + 0.15):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kanawa_b", "kusabi", "hoop", "shachi_sen", "board")):
        return False

    stilt = parts["hashira"][0]
    sleeper = parts["kanawa_a"][0]

    # 1. Obiki sleeper girder seats on stilt head and carries all 3 transverse neda joists
    sleeper_ok = (
        sleeper[0, 1] < stilt[1, 1] + 0.04
        and abs(0.5 * (sleeper[0, 2] + sleeper[1, 2]) - sz) < 0.06
        and len(parts["kanawa_b"]) == 3
        and all(jb[0, 1] <= sleeper[1, 1] + 0.04 and jb[1, 1] > sleeper[1, 1] + 0.12 for jb in parts["kanawa_b"])
    )

    # 2. All 4 wrought-iron V-clamps (hoop) embrace the outer joists and are pierced by the 4 chirp-nails (shachi_sen)!
    if len(parts["hoop"]) != 4 or len(parts["shachi_sen"]) != 4:
        return False
    clamps_engaged = True
    board_lo_y = min(b[0, 1] for b in parts["board"])
    board_hi_y = max(b[1, 1] for b in parts["board"])
    for nail in parts["shachi_sen"]:
        nx = 0.5 * (nail[0, 0] + nail[1, 0])
        nz = 0.5 * (nail[0, 2] + nail[1, 2])
        # Nail head engages floating floorboard at top, shaft pierces matching iron V-clamp below joist!
        touches_board = nail[1, 1] >= board_lo_y + 0.02 and nail[1, 1] <= board_hi_y + 0.04
        pierces_clamp = any(
            cl[0, 0] < nx < cl[1, 0]
            and cl[0, 2] < nz < cl[1, 2]
            and nail[0, 1] < cl[0, 1] - 0.02
            and nail[1, 1] > cl[1, 1] + 0.04
            for cl in parts["hoop"]
        )
        if not (touches_board and pierces_clamp):
            clamps_engaged = False
            break

    # 3. Tapered kusabi alignment shims seated tightly against central joist
    kus_ok = len(parts["kusabi"]) == 2 and all(
        abs(0.5 * (w[0, 0] + w[1, 0]) - sx) < 0.08 and w[0, 1] <= sleeper[1, 1] + 0.04
        for w in parts["kusabi"]
    )

    return bool(sleeper_ok and clamps_engaged and kus_ok)


def test_registered_and_watertight(built):
    assert "nijo_ninomaru" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("nijo_ninomaru") is monument.members
    assert len(built) > 4000
    assert all(m.is_volume for _, m in built)


def test_karamon_gate_split_level_ohiro_and_gold_screens(built):
    # Gilded Karamon ceremonial gate stands along z ≈ -8.65 with rich gold gable & collar hardware
    karamon_gold = [m for r, m in built if r == "gold" and -11.5 < m.bounds.mean(0)[2] < -5.8]
    assert len(karamon_gold) >= 20

    # Split-level Ohiroma audience hall: Ichi-no-ma tatami raised +0.38m above Ni-no-ma tatami!
    tatami_ys = sorted({round(float(m.bounds[1, 1]), 2) for r, m in built if r == "tatami"})
    assert len(tatami_ys) == 2
    assert 0.30 < (tatami_ys[1] - tatami_ys[0]) < 0.45

    # Eight Kano-school gilded screen panels along rear of Ohiroma
    screens = [m for r, m in built if r == "screen"]
    assert len(screens) == 8


def test_uguisu_bari_locked(built):
    assert _uguisu_bari_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.35, 0.0)),
        ("kanawa_a", (0.0, 0.0, 0.35)),
        ("kanawa_b", (0.0, 0.40, 0.0)),
        ("hoop", (0.35, 0.0, 0.0)),
        ("hoop", (0.0, -0.45, 0.0)),
        ("hoop", (0.0, 0.0, 0.35)),
        ("shachi_sen", (0.0, 0.55, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("board", (0.0, 0.35, 0.0)),
        ("kusabi", (0.40, 0.0, 0.0)),
    ],
)
def test_uguisu_bari_damage_detected(built, role, delta):
    assert not _uguisu_bari_locked(built, shift_role=role, delta=delta)
