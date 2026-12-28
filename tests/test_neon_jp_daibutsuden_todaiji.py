"""Structural verification and negative damage tests for Todai-ji Daibutsuden."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_kigumi import daibutsuyo_mast
from core.architecture.neon_jp_monuments import builder


def _daibutsuyo_seated(parts, x, z, head, tiers=6, radius=0.62, step_y=0.64):
    """Verify 6 through-arms pass between the laminated column cheeks and step progressively outward."""
    cheeks = [m for r, m in parts if r == "hashira" and (m.bounds[1][1] - m.bounds[0][1]) > 22.0]
    arms = sorted([m for r, m in parts if r == "sashi_hijiki"], key=lambda m: m.bounds[0][1])
    masus = [m for r, m in parts if r == "masu"]
    if len(cheeks) != 2 or len(arms) != tiers or len(masus) < tiers:
        return False
    # Check both full-height cheeks sit at exact head height, Z center, and bracket the arm channel
    c_left, c_right = sorted(cheeks, key=lambda m: m.bounds[0][0])
    arm_half = radius * 0.26
    for c in (c_left, c_right):
        if not (np.isclose(c.bounds[1][1], head, atol=1e-4) and np.isclose(c.centroid[2], z, atol=1e-4)):
            return False
    if not (np.isclose(c_left.bounds[1][0], x - arm_half, atol=1e-4)
            and np.isclose(c_right.bounds[0][0], x + arm_half, atol=1e-4)):
        return False
    # Each arm must sit centered inside the mortise channel and cantilever strictly farther than the arm below
    for idx, arm in enumerate(arms):
        alo, ahi = arm.bounds
        if not (np.isclose(alo[0], x - arm_half, atol=1e-4) and np.isclose(ahi[0], x + arm_half, atol=1e-4)):
            return False
        expected_y = head - tiers * step_y - 0.15 + idx * step_y
        if not np.isclose(alo[1], expected_y, atol=1e-3):
            return False
        expected_out = radius + 0.55 + idx * 0.56
        if not np.isclose(z - alo[2], expected_out, atol=1e-3):
            return False
    return True


@pytest.mark.parametrize("target_role", ["hashira", "sashi_hijiki"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_daibutsuyo_mast_negative_displacement(target_role, axis):
    parts = [(r, m.copy()) for r, m in daibutsuyo_mast(16.8, 1.6, -12.0, 27.6, side=-1, tiers=6, radius=0.62, step_y=0.64)]
    assert _daibutsuyo_seated(parts, 16.8, -12.0, 27.6)
    for r, m in parts:
        if r == target_role and (target_role != "hashira" or (m.bounds[1][1] - m.bounds[0][1]) > 22.0):
            m.apply_translation(0.10 * axis)
            break
    assert not _daibutsuyo_seated(parts, 16.8, -12.0, 27.6)


def test_daibutsuden_todaiji_monument_structure():
    counts = Counter()
    max_y = -1e9
    shibi_high = 0
    lantern_parts = 0
    for role, mesh in builder("daibutsuden_todaiji")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "gold" and hi[1] > 43.0:
            shibi_high += 1
        if role == "bronze" and mesh.centroid[2] < -26.0:
            lantern_parts += 1

    total = sum(counts.values())
    assert total >= 4000, f"Expected monumental member count >= 4000, got {total}"
    assert counts["sashi_hijiki"] >= 200, "Daibutsuden must feature rich multi-tier sashi-hijiki through-brackets"
    assert counts["lotus"] >= 56, "Great Buddha must sit on a double-ring golden lotus dais"
    assert shibi_high >= 2, "Must have twin monumental golden shibi ridge horns above 43m"
    assert lantern_parts >= 10, "Forecourt must include the octagonal bronze Hakkaku-toro lantern"
    assert max_y > 45.0
