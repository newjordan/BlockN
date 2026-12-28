"""Structural verification and negative damage tests for Tōshōdai-ji Kondō Golden Hall."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_toshodaiji_kondo as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _niju_koryo_truss_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis load path & tenon lock of Tenpyo double-tier rainbow truss (Niju-koryo)."""
    sx, sy, sz = monument.NIJU_KORYO_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("kanawa_a", "kusabi", "ari_o", "kanawa_b", "shachi_sen", "spine"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 1.4 or abs(c[2] - sz) > 3.6 or not (sy - 0.5 < c[1] < sy + 5.0):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("kanawa_a", "kusabi", "ari_o", "kanawa_b", "shachi_sen", "spine")):
        return False

    lower = parts["kanawa_a"][0]
    upper = parts["ari_o"][0]
    pin = parts["shachi_sen"][0]
    spine = parts["spine"][0]

    # Bounding boxes for flanking bottle-struts (kusabi) & central bottle-strut (kanawa_b)
    kb_lo = np.min([b[0] for b in parts["kanawa_b"]], axis=0)
    kb_hi = np.max([b[1] for b in parts["kanawa_b"]], axis=0)
    kus_lo_y = min(b[0, 1] for b in parts["kusabi"])
    kus_hi_y = max(b[1, 1] for b in parts["kusabi"])

    # 1. Flanking bottle-struts seat on lower rainbow beam and carry upper rainbow beam
    struts_seat = (
        kus_lo_y <= lower[1, 1] + 0.05
        and kus_lo_y >= lower[0, 1] + 0.25
        and abs(upper[0, 1] - (kus_hi_y + 0.34)) < 0.20
    )

    # 2. Central bottle-strut seats cleanly on upper rainbow beam crown & aligns on x=0, z=0
    central_seat = (
        abs(kb_lo[1] - (upper[1, 1] - 0.04)) < 0.16
        and abs(0.5 * (kb_lo[0] + kb_hi[0]) - sx) < 0.10
        and abs(0.5 * (kb_lo[2] + kb_hi[2]) - sz) < 0.10
    )

    # 3. Vertical tenon pin (shachi_sen) locks upper rainbow beam -> central bottle-strut -> daito!
    pin_locks = (
        pin[0, 1] < upper[1, 1] - 0.15
        and pin[1, 1] > kb_hi[1] + 0.15
        and abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.08
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.08
    )

    # 4. Ridge purlin (spine) rests centered directly over the central bottle-strut bracket crown
    spine_seated = (
        abs(spine[0, 1] - (kb_hi[1] + 0.46)) < 0.18
        and abs(0.5 * (spine[0, 2] + spine[1, 2]) - sz) < 0.10
        and abs(0.5 * (lower[0, 0] + lower[1, 0]) - sx) < 0.12
        and abs(0.5 * (upper[0, 0] + upper[1, 0]) - sx) < 0.12
    )

    return bool(struts_seat and central_seat and pin_locks and spine_seated)


def test_registered_and_watertight(built):
    assert "toshodaiji_kondo" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("toshodaiji_kondo") is monument.members
    assert len(built) > 4500
    assert all(m.is_volume for _, m in built)


def test_open_loggia_triad_and_yosemune_shibi(built):
    # Open 7-bay front loggia (fukihanachi) has 8 entasis columns along z = -6.30 and ZERO plaster wall at z = -6.30!
    front_cols = [
        m for r, m in built
        if r == "hashira" and abs(m.bounds.mean(0)[2] - (-6.30)) < 0.15 and m.bounds[0, 1] < 2.0
    ]
    assert len(front_cols) == 8
    front_plaster = [
        m for r, m in built
        if r == "plaster" and abs(m.bounds.mean(0)[2] - (-6.30)) < 0.25
    ]
    assert len(front_plaster) == 0

    # Three golden lotus daises on the Shumidan for the Tenpyo Triad (Rushana, Yakushi, Senju Kannon)
    lotus_bases = [m for r, m in built if r == "lotus"]
    assert len(lotus_bases) == 4  # 2-tier lotus for Rushana + 1 each for Yakushi & Senju Kannon

    # Monumental Shibi ridge horns crowning the Yosemune main ridge above y = 13.5m
    shibi = [m for r, m in built if r == "gold" and m.bounds[1, 1] > 14.0]
    assert len(shibi) >= 2


def test_niju_koryo_truss_locked(built):
    assert _niju_koryo_truss_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.45, 0.0, 0.0)),
        ("kanawa_a", (0.0, -0.50, 0.0)),
        ("kusabi", (0.0, 0.45, 0.0)),
        ("ari_o", (0.45, 0.0, 0.0)),
        ("ari_o", (0.0, 0.50, 0.0)),
        ("kanawa_b", (0.45, 0.0, 0.0)),
        ("kanawa_b", (0.0, 0.0, 0.45)),
        ("shachi_sen", (0.0, 1.35, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
        ("spine", (0.0, 0.45, 0.0)),
    ],
)
def test_niju_koryo_truss_damage_detected(built, role, delta):
    assert not _niju_koryo_truss_locked(built, shift_role=role, delta=delta)
