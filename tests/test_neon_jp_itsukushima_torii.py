"""Structural verification and negative damage tests for Itsukushima-jinja & O-Torii."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_itsukushima_torii import TORII_JOINT_STATION, ryobu_torii_buttress_joint
from core.architecture.neon_jp_monuments import builder


def _ryobu_joint_locked(parts, cx, y_tie, cz, buttress_dz=2.35, tie_h=0.44, tie_w=0.30):
    """Verify continuous Z-tie passes cleanly through main pillar & both chigo-bashira buttress legs,
    locked by the central tapered kusabi wedge and twin transverse shachi_sen pins."""
    tie = [m for r, m in parts if r == "kanawa_a"]
    wedge = [m for r, m in parts if r == "kusabi"]
    pins = sorted([m for r, m in parts if r == "shachi_sen"], key=lambda m: m.centroid[2])
    if len(tie) != 1 or len(wedge) != 1 or len(pins) != 2:
        return False
    t, w = tie[0], wedge[0]
    ht = tie_w / 2.0
    # Cross-tie must align squarely in X, Y, and Z spanning both buttress legs
    if not (np.isclose(t.bounds[0][0], cx - ht, atol=1e-4)
            and np.isclose(t.bounds[1][0], cx + ht, atol=1e-4)
            and np.isclose(t.bounds[0][1], y_tie, atol=1e-4)
            and np.isclose(t.bounds[1][1], y_tie + tie_h, atol=1e-4)
            and np.isclose(t.centroid[2], cz, atol=1e-4)):
        return False
    # Tapered wedge must rest flush directly on top of the tie inside the main column
    if not (np.isclose(w.bounds[0][1], y_tie + tie_h, atol=1e-4)
            and np.isclose(w.centroid[0], cx, atol=1e-4)
            and np.isclose(w.centroid[2], cz, atol=0.04)):
        return False
    # Both transverse draw-pins must pierce squarely through the fore & aft buttress legs inside the tie depth
    for p, sz in zip(pins, (-1, 1)):
        if not (np.isclose(p.centroid[0], cx, atol=1e-4)
                and np.isclose(p.centroid[1], y_tie + 0.22, atol=1e-4)
                and np.isclose(p.centroid[2], cz + sz * buttress_dz, atol=1e-4)):
            return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kusabi", "shachi_sen"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_ryobu_torii_joint_negative_displacement(target_role, axis):
    tx, ty, tz = TORII_JOINT_STATION
    parts = [(r, m.copy()) for r, m in ryobu_torii_buttress_joint(tx, ty, tz)]
    assert all(m.is_volume for _, m in parts)
    assert _ryobu_joint_locked(parts, tx, ty, tz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _ryobu_joint_locked(parts, tx, ty, tz)


def test_itsukushima_torii_monument_structure():
    counts = Counter()
    max_y = -1e9
    torii_high = 0
    stilts_in_sea = 0
    for role, mesh in builder("itsukushima_torii")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if mesh.centroid[2] < -20.0 and hi[1] > 14.5:
            torii_high += 1
        if role == "stilt" and lo[1] < 0.25:
            stilts_in_sea += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert torii_high >= 20, "Grand O-Torii curved kasagi lintel must soar above 14.5m in the bay"
    assert stilts_in_sea >= 100, "Floating shrine & kairo must stand on tidal sea stilts"
    assert counts["shachi_sen"] == 4 and counts["kanawa_a"] == 2
    assert max_y > 16.0
