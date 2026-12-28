"""Structural verification and negative damage tests for Ise Jingu Naiku Inner Sanctuary."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_ise_naiku import MUNAMOCHI_STATION, munamochi_ridge_cradle_joint
from core.architecture.neon_jp_monuments import builder


def _munamochi_cradle_locked(parts, cx, y_cradle, cz, col_w=0.64, ridge_w=0.44, ridge_h=0.48):
    """Verify ridge beam sits flush inside the forked munamochi cradle cheeks, pinned by shachi_sen & braced by muchi-kake."""
    spine = [m for r, m in parts if r == "spine"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    ties = [m for r, m in parts if r in ("kanawa_a", "kanawa_b")]
    if len(spine) != 1 or len(pin) != 1 or len(ties) != 2:
        return False
    sp, p = spine[0], pin[0]
    hw, hr = col_w / 2.0, ridge_w / 2.0
    # Ridge beam seats flush inside the Z cradle cheeks at y_cradle
    if not (np.isclose(sp.bounds[0][1], y_cradle, atol=1e-4)
            and np.isclose(sp.bounds[1][1], y_cradle + ridge_h, atol=1e-4)
            and np.isclose(sp.bounds[0][2], cz - hr, atol=1e-4)
            and np.isclose(sp.bounds[1][2], cz + hr, atol=1e-4)
            and np.isclose(sp.bounds[1][0], cx + 1.05, atol=1e-4)):
        return False
    # Transverse draw-pin pierces squarely through both cradle cheeks & ridge beam
    if not (np.isclose(p.centroid[0], cx, atol=1e-4)
            and np.isclose(p.centroid[1], y_cradle + 0.24, atol=1e-4)
            and np.isclose(p.centroid[2], cz, atol=1e-4)
            and p.bounds[0][2] < cz - hw and p.bounds[1][2] > cz + hw):
        return False
    # Twin muchi-kake ties sit symmetrically on the ±X faces directly below the cradle
    ta, tb = sorted(ties, key=lambda m: m.centroid[0])
    if not (np.isclose(ta.bounds[0][0], cx - hw - 0.08, atol=1e-4)
            and np.isclose(tb.bounds[1][0], cx + hw + 0.08, atol=1e-4)
            and np.isclose(ta.centroid[1], y_cradle - 0.35, atol=1e-4)
            and np.isclose(tb.centroid[1], y_cradle - 0.35, atol=1e-4)
            and np.isclose(ta.centroid[2], cz, atol=1e-4)
            and np.isclose(tb.centroid[2], cz, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["spine", "shachi_sen", "kanawa_a", "kanawa_b"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_munamochi_cradle_negative_displacement(target_role, axis):
    mx, my, mz = MUNAMOCHI_STATION
    parts = [(r, m.copy()) for r, m in munamochi_ridge_cradle_joint(mx, my, mz)]
    assert all(m.is_volume for _, m in parts)
    assert _munamochi_cradle_locked(parts, mx, my, mz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _munamochi_cradle_locked(parts, mx, my, mz)


def test_ise_naiku_monument_structure():
    counts = Counter()
    max_y = -1e9
    main_katsuogi_bands = 0
    hoden_roofs = 0
    for role, mesh in builder("ise_naiku")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        cx, cy, cz = mesh.centroid
        # Count central gold collar bands on the 10 main Shoden Katsuogi logs!
        if role == "gold" and abs(cz) < 0.1 and 12.9 < cy < 13.4:
            main_katsuogi_bands += 1
        if role == "fascia" and cz > 6.5 and cy > 4.5:
            hoden_roofs += 1

    total = sum(counts.values())
    assert total >= 3200, f"Expected monumental member count >= 3200, got {total}"
    assert main_katsuogi_bands == 10, f"Ise Naiku Shoden must have exactly 10 Katsuogi logs, got {main_katsuogi_bands}"
    assert hoden_roofs >= 100, "Must include flanking twin Hoden sacred treasure houses"
    assert max_y > 15.0
