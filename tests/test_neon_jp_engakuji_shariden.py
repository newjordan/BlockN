"""Structural verification and negative damage tests for Engaku-ji Shariden Reliquary Hall."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_engakuji_shariden as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _ebi_koryo_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of outer aisle stilt, inner nave column, daiwa plate, S-curved ebi-koryo & pin."""
    sx, sy, sz = monument.EBI_KORYO_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("stilt", "hashira", "keta", "kanawa_a", "kusabi", "shachi_sen", "masu"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 0.92 or not (sz - 1.55 < c[2] < sz + 0.95) or not (sy - 1.65 < c[1] < sy + 1.45):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("stilt", "hashira", "keta", "kanawa_a", "kusabi", "shachi_sen", "masu")):
        return False

    out_p = parts["stilt"][0]
    in_p = max(parts["hashira"], key=lambda b: b[1, 1])
    daiwa = max(parts["keta"], key=lambda b: b[1, 1])
    ebi = parts["kanawa_a"][0]
    pin = parts["shachi_sen"][0]
    daito = max(parts["masu"], key=lambda b: b[1, 1])

    # 1. S-curved Ebi-koryo shrimp-beam bridges cleanly from outer aisle pillar foot up into inner nave column!
    ebi_ok = (
        ebi[0, 2] < out_p[0, 2] - 0.02
        and ebi[1, 2] > in_p[1, 2] + 0.02
        and ebi[0, 1] <= daiwa[1, 1]
        and ebi[1, 1] > ebi[0, 1] + 0.95
        and abs(0.5 * (ebi[0, 0] + ebi[1, 0]) - sx) < 0.06
        and len(parts["kusabi"]) == 2
        and all(w[0, 1] < ebi[1, 1] and w[1, 1] > ebi[1, 1] - 0.45 for w in parts["kusabi"])
    )

    # 2. Vertical shachi-sen lock-pin pierces outer pillar -> daiwa architrave -> shrimp-beam foot -> daito!
    pin_ok = (
        pin[0, 1] < out_p[1, 1] - 0.25
        and pin[1, 1] > daito[1, 1] + 0.08
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.05
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - (sz - 1.15)) < 0.05
        and daito[0, 1] <= ebi[0, 1] + 0.35
    )

    return bool(ebi_ok and pin_ok)


def test_registered_and_watertight(built):
    assert "engakuji_shariden" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("engakuji_shariden") is monument.members
    assert len(built) > 5000
    assert all(m.is_volume for _, m in built)


def test_dense_tsumegumi_brackets_and_shari_to_altar(built):
    # Rich dense Zenshuyo tsumegumi bracketry (masu + hijiki + makito + odaruki > 800!)
    bracket_parts = [m for r, m in built if r in ("masu", "hijiki", "makito", "odaruki")]
    assert len(bracket_parts) > 800

    # Golden Shari-to relic stupa enshrined at center of nave
    stupa_gold = [
        m for r, m in built
        if r == "gold" and abs(m.bounds.mean(0)[0]) < 0.8 and abs(m.bounds.mean(0)[2] - 0.15) < 0.8
        and 2.2 < m.bounds.mean(0)[1] < 5.2
    ]
    assert len(stupa_gold) >= 3


def test_ebi_koryo_locked(built):
    assert _ebi_koryo_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.35, 0.0, 0.0)),
        ("kanawa_a", (0.0, 0.45, 0.0)),
        ("kanawa_a", (0.0, 0.0, 0.55)),
        ("keta", (0.0, -0.45, 0.0)),
        ("kusabi", (0.0, 0.55, 0.0)),
        ("shachi_sen", (0.0, 0.65, 0.0)),
        ("shachi_sen", (0.30, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.30)),
        ("masu", (0.0, 0.55, 0.0)),
    ],
)
def test_ebi_koryo_damage_detected(built, role, delta):
    assert not _ebi_koryo_locked(built, shift_role=role, delta=delta)
