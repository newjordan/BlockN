"""Structural verification and negative damage tests for Hōryū-ji Chūmon Inner Gate."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_horyuji_chumon as monument
from core.architecture import neon_jp_monuments


@pytest.fixture(scope="module")
def built():
    items = list(monument.members())
    return items


def _portal_joint_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of central entasis pillar, ari-tsugi lintel, hozo pin & daito block."""
    sx, sy, sz = monument.ASUKA_PORTAL_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "ari_o", "ari_me", "shachi_sen", "masu", "kusabi"):
            continue
        c = mesh.bounds.mean(0)
        if abs(c[0] - sx) > 1.4 or abs(c[2] - sz) > 1.0 or not (sy - 1.1 < c[1] < sy + 1.1):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "ari_o", "ari_me", "shachi_sen", "masu", "kusabi")):
        return False

    ao = parts["ari_o"][0]
    am = parts["ari_me"][0]
    pin = parts["shachi_sen"][0]
    masu = parts["masu"][0]
    col = parts["hashira"][0]

    # 1. Dovetail scarf overlap along X at x=0 and aligned along Y & Z
    x_overlap = min(ao[1, 0], am[1, 0]) - max(ao[0, 0], am[0, 0])
    z_overlap = min(ao[1, 2], am[1, 2]) - max(ao[0, 2], am[0, 2])
    y_overlap = min(ao[1, 1], am[1, 1]) - max(ao[0, 1], am[0, 1])
    if x_overlap < 0.40 or z_overlap < 0.25 or y_overlap < 0.25:
        return False

    # 2. Vertical hozo pin bridges column top -> ari-tsugi lintel -> daito bearing block
    pin_bridges_col = pin[0, 1] < col[1, 1] - 0.05
    pin_bridges_lintel = pin[0, 1] < ao[0, 1] and pin[1, 1] > ao[1, 1]
    pin_bridges_masu = pin[1, 1] > masu[0, 1] + 0.08
    pin_centered = (
        abs(0.5 * (pin[0, 0] + pin[1, 0]) - sx) < 0.06
        and abs(0.5 * (pin[0, 2] + pin[1, 2]) - sz) < 0.06
    )
    return bool(pin_bridges_col and pin_bridges_lintel and pin_bridges_masu and pin_centered)


def test_registered_and_watertight(built):
    assert "horyuji_chumon" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("horyuji_chumon") is monument.members
    assert len(built) > 3500
    assert all(m.is_volume for _, m in built)


def test_twin_portal_central_column_and_cloisters(built):
    # Central entasis pillar stands directly on centerline x=0 at the front portal
    sx, sy, sz = monument.ASUKA_PORTAL_STATION
    center_cols = [
        m for r, m in built
        if r == "vermilion" and abs(m.bounds.mean(0)[0] - sx) < 0.12 and abs(m.bounds.mean(0)[2] - sz) < 0.12
    ]
    assert len(center_cols) >= 2

    # Flanking Kairo cloister wings extend symmetrically beyond x=±16m
    xs_min = min(m.bounds[0, 0] for _, m in built)
    xs_max = max(m.bounds[1, 0] for _, m in built)
    assert xs_min < -16.5 and xs_max > 16.5

    # Twin shibi ridge horns crown the upper roof
    shibi = [m for r, m in built if r == "gold" and m.bounds[1, 1] > 15.2]
    assert len(shibi) >= 2


def test_nio_guardians_and_brackets(built):
    # Two Nio guardian statues seated on stone daises inside outer bays (±4.5)
    daises = [m for r, m in built if r == "dais"]
    assert len(daises) == 2
    assert abs(daises[0].bounds.mean(0)[0] + daises[1].bounds.mean(0)[0]) < 0.1

    # Rich Asuka kumo-hijiki cloud-scroll bracketry
    hijiki = [m for r, m in built if r == "hijiki"]
    assert len(hijiki) >= 40


def test_asuka_portal_joinery_locked(built):
    assert _portal_joint_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("ari_o", (-0.50, 0.0, 0.0)),
        ("ari_me", (0.50, 0.0, 0.0)),
        ("ari_o", (0.0, 0.45, 0.0)),
        ("ari_me", (0.0, 0.0, 0.45)),
        ("shachi_sen", (0.0, 0.85, 0.0)),
        ("shachi_sen", (0.35, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.35)),
        ("masu", (0.0, 0.65, 0.0)),
    ],
)
def test_asuka_portal_joinery_damage_detected(built, role, delta):
    assert not _portal_joint_locked(built, shift_role=role, delta=delta)
