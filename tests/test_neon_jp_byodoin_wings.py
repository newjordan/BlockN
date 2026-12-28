"""Structural verification and negative damage tests for Byodo-in Phoenix Hall."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_byodoin_wings import WATARI_STATION, watari_ago_crossing
from core.architecture.neon_jp_monuments import builder


def _watari_ago_seated(parts, cx, y, cz, w=0.32, h=0.36, notch=0.11):
    """Verify upper Z-girder seats cleanly into lower X-girder saddle notch with exact orthogonal overlap."""
    lower, upper = parts
    llo, lhi = lower.bounds
    ulo, uhi = upper.bounds
    # Lower girder vertical & Z bounds
    if not (np.isclose(llo[1], y, atol=1e-4) and np.isclose(lhi[1], y + h, atol=1e-4)):
        return False
    if not (np.isclose(llo[2], cz - w / 2, atol=1e-4) and np.isclose(lhi[2], cz + w / 2, atol=1e-4)):
        return False
    if not np.isclose(0.5 * (llo[0] + lhi[0]), cx, atol=1e-4):
        return False
    # Upper girder must interlock down into the saddle notch by 2 * notch!
    expected_y_up = y + h - 2.0 * notch
    if not (np.isclose(ulo[1], expected_y_up, atol=1e-4) and np.isclose(uhi[1], expected_y_up + h, atol=1e-4)):
        return False
    if not (np.isclose(ulo[0], cx - w / 2, atol=1e-4) and np.isclose(uhi[0], cx + w / 2, atol=1e-4)):
        return False
    if not np.isclose(0.5 * (ulo[2] + uhi[2]), cz, atol=1e-4):
        return False
    return True


@pytest.mark.parametrize("piece", [0, 1])
@pytest.mark.parametrize("axis", np.eye(3))
def test_watari_ago_negative_displacement(piece, axis):
    wx, wy, wz = WATARI_STATION
    parts = [mesh.copy() for _, mesh in watari_ago_crossing(wx, wy, wz)]
    assert _watari_ago_seated(parts, wx, wy, wz)
    parts[piece].apply_translation(0.06 * axis)
    assert not _watari_ago_seated(parts, wx, wy, wz)


def test_byodoin_wings_monument_structure():
    counts = Counter()
    max_y = -1e9
    left_wing = 0
    right_wing = 0
    tail_parts = 0
    phoenix_high = 0
    for role, mesh in builder("byodoin_wings")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        cx, cy, cz = mesh.centroid
        if cx < -14.0:
            left_wing += 1
        if cx > 14.0:
            right_wing += 1
        if cz > 10.5 and abs(cx) < 5.0:
            tail_parts += 1
        if role == "gold" and hi[1] > 17.5 and abs(cx) > 4.0:
            phoenix_high += 1

    total = sum(counts.values())
    assert total >= 4000, f"Expected monumental member count >= 4000, got {total}"
    # Bilateral symmetry between left and right phoenix wings!
    assert abs(left_wing - right_wing) <= 4, f"Wings must be symmetrical: left={left_wing}, right={right_wing}"
    assert left_wing >= 500 and tail_parts >= 120
    assert counts["kanawa_a"] == counts["kanawa_b"] == 4  # 4 corner watari-ago crossings
    assert phoenix_high >= 16, "Must have twin sculpted golden Ho-o phoenixes atop Chudo ridge"
    assert max_y > 18.8
