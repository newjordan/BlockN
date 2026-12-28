"""Structural verification and negative damage tests for Kita-Nōbutai Classical Noh Stage."""
from __future__ import annotations

import numpy as np
import pytest

from core.architecture import neon_jp_monuments
from core.architecture import neon_jp_nohgaku_butai as monument


@pytest.fixture(scope="module")
def built():
    return list(monument.members())


def _corner_acoustic_joint_locked(items, shift_role: str | None = None, delta=(0.0, 0.0, 0.0)) -> bool:
    """Verify 3-axis interlock of Metsuke-bashira post, kanawa_a/b perimeter sills, shachi-sen pin & kusabi."""
    sx, sy, sz = monument.NOH_RESONANCE_STATION
    parts = {}
    for role, mesh in items:
        if role not in ("hashira", "kanawa_a", "kanawa_b", "shachi_sen", "kusabi", "bronze"):
            continue
        c = mesh.bounds.mean(0)
        if not (sx - 0.3 < c[0] < sx + 1.8 and sz - 0.3 < c[2] < sz + 1.8 and -0.1 < c[1] < sy + 1.2):
            continue
        b = mesh.bounds.copy()
        if role == shift_role:
            b = b + np.asarray(delta, dtype=float)
        parts.setdefault(role, []).append(b)

    if not all(k in parts for k in ("hashira", "kanawa_a", "kanawa_b", "shachi_sen", "kusabi", "bronze")):
        return False

    post = min(parts["hashira"], key=lambda b: b[0, 1])
    ka = parts["kanawa_a"][0]
    kb = parts["kanawa_b"][0]
    pin = parts["shachi_sen"][0]
    wed = parts["kusabi"][0]

    # 1. Both orthogonal perimeter sills seat into the Metsuke-bashira corner post
    ka_in_post = ka[0, 0] < post[1, 0] - 0.15 and abs(0.5 * (ka[0, 2] + ka[1, 2]) - sz) < 0.08
    kb_in_post = kb[0, 2] < post[1, 2] - 0.15 and abs(0.5 * (kb[0, 0] + kb[1, 0]) - sx) < 0.08
    ka_kb_level = min(ka[1, 1], kb[1, 1]) - max(ka[0, 1], kb[0, 1]) > 0.14

    # 2. Draw-pin pierces post + both perimeter sill zones across all 3 axes
    pin_locks = (
        pin[0, 0] < post[0, 0] - 0.04
        and pin[1, 0] > post[1, 0] + 0.04
        and pin[0, 2] < post[0, 2] - 0.04
        and pin[1, 2] > post[1, 2] + 0.04
        and pin[0, 1] >= kb[0, 1]
        and pin[1, 1] <= ka[1, 1]
    )

    # 3. Diagonal kusabi wedge locks the inside corner between kanawa_a and kanawa_b
    wed_locks = (
        wed[0, 0] < ka[1, 0]
        and wed[0, 0] < post[1, 0] + 0.05
        and wed[0, 2] < post[1, 2] + 0.05
        and wed[1, 1] > ka[0, 1] + 0.15
        and wed[0, 1] < kb[1, 1] - 0.15
    )

    # 4. Ceramic acoustic resonance jar rests directly under the sounding deck (clear below floor joists!)
    jar_top = max(b[1, 1] for b in parts["bronze"])
    jar_bot = min(b[0, 1] for b in parts["bronze"])
    jar_seated = (0.0 <= jar_bot <= 0.25) and (jar_top < sy - 0.16)

    return bool(ka_in_post and kb_in_post and ka_kb_level and pin_locks and wed_locks and jar_seated)


def test_registered_and_watertight(built):
    assert "nohgaku_butai" in neon_jp_monuments.STREAMS
    assert neon_jp_monuments.builder("nohgaku_butai") is monument.members
    assert len(built) > 3500
    assert all(m.is_volume for _, m in built)


def test_acoustic_jars_pines_and_agemaku(built):
    # 7 ceramic resonance jars (3 tapered tiers each = 21 bronze meshes) underneath the stage & bridgeway
    jars = [m for r, m in built if r == "bronze" and m.bounds[1, 1] < monument.Y_STAGE]
    assert len(jars) == 21

    # 5-color Agemaku entrance curtain at west end of Hashigakari (x ≈ -11.4)
    curtain_roles = {
        r for r, m in built
        if abs(m.bounds.mean(0)[0] - (-11.4)) < 0.15 and 1.2 < m.bounds.mean(0)[1] < 4.2
    }
    assert {"moss", "gold", "vermilion", "white_lacquer", "kawara"}.issubset(curtain_roles)

    # Three graduated San-no-matsu pines in front of Hashigakari (z ≈ 1.65)
    pine_trunks = [
        m for r, m in built
        if r == "brace" and abs(m.bounds.mean(0)[2] - 1.65) < 0.25 and m.bounds[0, 1] < 0.25
    ]
    assert len(pine_trunks) == 3


def test_corner_acoustic_joinery_locked(built):
    assert _corner_acoustic_joint_locked(built)


@pytest.mark.parametrize(
    "role,delta",
    [
        ("kanawa_a", (0.60, 0.0, 0.0)),
        ("kanawa_a", (0.0, 0.0, 0.45)),
        ("kanawa_b", (0.0, 0.0, 0.60)),
        ("kanawa_b", (0.45, 0.0, 0.0)),
        ("kanawa_a", (0.0, 0.40, 0.0)),
        ("shachi_sen", (0.45, 0.0, 0.0)),
        ("shachi_sen", (0.0, 0.0, 0.45)),
        ("shachi_sen", (0.0, 0.45, 0.0)),
        ("kusabi", (0.40, 0.0, 0.0)),
        ("bronze", (0.0, 0.35, 0.0)),
    ],
)
def test_corner_acoustic_joinery_damage_detected(built, role, delta):
    assert not _corner_acoustic_joint_locked(built, shift_role=role, delta=delta)
