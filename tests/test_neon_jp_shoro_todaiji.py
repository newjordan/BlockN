"""Structural verification and negative damage tests for Tōdai-ji Shōrō Great Belfry."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_shoro_todaiji as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _bell_yoke_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis load path of the Great Bell suspension yoke: girders -> saddle yoke -> shackle -> ryuzu."""
    sx, sy, sz = monument.BELL_YOKE_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("kanawa_a", "kanawa_b", "ari_o", "kusabi", "hoop", "shachi_sen", "bronze"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 1.8 or abs(c[2] - sz) > 1.2 or not (sy - 1.65 < c[1] < sy + 0.85):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("kanawa_a", "kanawa_b", "ari_o", "kusabi", "hoop", "shachi_sen", "bronze")):
        return False

    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    yoke = parts["ari_o"][0]
    pin = parts["shachi_sen"][0]

    hoop_lo = np.min([b[0] for b in parts["hoop"]], axis=0)
    hoop_hi = np.max([b[1] for b in parts["hoop"]], axis=0)
    bell_lo = np.min([b[0] for b in parts["bronze"]], axis=0)
    bell_hi = np.max([b[1] for b in parts["bronze"]], axis=0)

    # 1. Saddle yoke spans cleanly across BOTH parallel suspension girders (kanawa_a at -Z, kanawa_b at +Z)
    yoke_bridges_girders = (
        yoke[0, 2] < ka[0, 2] - 0.15
        and yoke[1, 2] > kb[1, 2] + 0.15
        and yoke[0, 1] < ka[1, 1] - 0.15
        and yoke[1, 1] > ka[1, 1] + 0.20
        and abs(0.5 * (ka[0, 1] + ka[1, 1]) - 0.5 * (kb[0, 1] + kb[1, 1])) < 0.10
    )

    # 2. Horizontal shear pin pierces both the saddle yoke and the forged iron shackle straps
    pin_locks = (
        pin[0, 0] < hoop_lo[0] - 0.10
        and pin[1, 0] > hoop_hi[0] + 0.10
        and pin[0, 1] > yoke[0, 1] + 0.25
        and pin[1, 1] < yoke[1, 1] - 0.05
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.08
    )

    # 3. Forged iron shackle embraces the saddle yoke at top and engages the bronze ryuzu bell crown below!
    shackle_engages_bell = (
        hoop_hi[1] > yoke[1, 1] + 0.04
        and hoop_lo[1] < bell_hi[1] - 0.20
        and hoop_lo[1] > bell_lo[1] + 0.45
        and abs(0.5 * (hoop_lo[0] + hoop_hi[0]) - sx) < 0.08
        and abs(0.5 * (hoop_lo[2] + hoop_hi[2]) - sz) < 0.08
    )

    # 4. Twin tapered kusabi wedges seated tightly between girders and saddle yoke
    kus_ok = all(
        b[0, 1] <= ka[1, 1] + 0.04 and b[1, 1] >= yoke[0, 1] + 0.20 and abs(0.5 * (b[0, 0] + b[1, 0]) - sx) < 0.12
        for b in parts["kusabi"]
    )

    return bool(yoke_bridges_girders and pin_locks and shackle_engages_bell and kus_ok)


def test_registered_and_watertight(built):
    assert "shoro_todaiji" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("shoro_todaiji") is monument.members
    assert len(built) > 4000
    assert all(m.is_volume for _, m in built)


def test_bonsho_bell_shumoku_ram_and_bastion(built):
    # Colossal Bonsho bell hangs cleanly suspended above the granite deck (clearance > 0.7m!)
    bell_parts = [m for r, m in built if r == "bronze"]
    assert len(bell_parts) >= 7
    bell_bot = min(m.bounds[0, 1] for m in bell_parts)
    assert monument.Y_PODIUM + 0.70 < bell_bot < monument.Y_PODIUM + 1.00

    # Horizontal Shumoku striking ram aligned directly along x=0 facing the bell's -Z lotus medallion
    rams = [m for r, m in built if r == "shinbashira"]
    assert len(rams) == 1
    assert abs(rams[0].bounds.mean(0)[0]) < 0.05
    assert rams[0].bounds[1, 2] < -1.40

    # 12 massive perimeter Daibutsuyo columns
    cols = [m for r, m in built if r == "hashira"]
    assert len(cols) == 12


def test_bell_yoke_joinery_locked(built):
    assert _bell_yoke_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.0, 0.45, 0.0)),
        ("kanawa_b", (0.0, -0.45, 0.0)),
        ("ari_o", (0.0, 0.55, 0.0)),
        ("ari_o", (0.0, 0.0, 0.65)),
        ("hoop", (0.0, 0.60, 0.0)),
        ("hoop", (0.35, 0.0, 0.0)),
        ("hoop", (0.0, 0.0, 0.35)),
        ("shachi_sen", (0.55, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.45, 0.0)),
        ("kusabi", (0.40, 0.0, 0.0)),
        ("bronze", (0.0, -0.60, 0.0)),
    ],
)
def test_bell_yoke_joinery_damage_detected(built, role, delta):
    assert not _bell_yoke_locked(built, shift_role=role, delta=delta)
