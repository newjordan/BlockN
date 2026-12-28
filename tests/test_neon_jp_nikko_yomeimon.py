"""Structural verification and negative damage tests for Nikko Yomeimon & Shinkyo Bridge."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_kigumi import mitesaki_bracket
from core.architecture.neon_jp_monuments import builder


def _mitesaki_3tier_stacked(parts, x, y, z, side=-1, step=0.40, scale=0.68):
    """Verify all 3 bracket tiers stack flush in Y and match exact outward Z cantilever reach."""
    hijikis = sorted([m for r, m in parts if r == "hijiki"], key=lambda m: m.bounds[0][1])
    od = [m for r, m in parts if r == "odaruki"]
    if len(hijikis) != 3 or len(od) != 1:
        return False
    for t, h in enumerate(hijikis):
        lo, hi = h.bounds
        expected_y0 = y + (t * 0.54 + 0.32) * scale
        expected_reach = (step * (t + 1) + 0.24) * scale
        reach = z - lo[2] if side < 0 else hi[2] - z
        if not (np.isclose(lo[1], expected_y0, atol=1e-3)
                and np.isclose(0.5 * (lo[0] + hi[0]), x, atol=1e-4)
                and np.isclose(reach, expected_reach, atol=1e-3)):
            return False
    olo, ohi = od[0].bounds
    expected_od_out = z + side * (step * 3.55 * scale)
    if not (np.isclose(0.5 * (olo[0] + ohi[0]), x, atol=1e-4)
            and np.isclose(olo[2] if side < 0 else ohi[2], expected_od_out, atol=1e-3)
            and olo[1] < y + 0.4 * scale and ohi[1] > y + 1.5 * scale):
        return False
    return True


@pytest.mark.parametrize("target_role", ["hijiki", "odaruki"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_mitesaki_3tier_negative_displacement(target_role, axis):
    parts = [
        (r, m.copy())
        for r, m in mitesaki_bracket(0.0, 11.75, -3.2, -1, tiers=3, step=0.40, scale=0.68, axis="z", include_odaruki=True)
    ]
    assert _mitesaki_3tier_stacked(parts, 0.0, 11.75, -3.2)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.18 * axis)
            break
    assert not _mitesaki_3tier_stacked(parts, 0.0, 11.75, -3.2)


def test_nikko_yomeimon_monument_structure():
    counts = Counter()
    max_y = -1e9
    bridge_red = 0
    white_cols = 0
    side_karahafu = 0
    for role, mesh in builder("nikko_yomeimon")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        cx, cy, cz = mesh.centroid
        if role == "vermilion" and cz < -14.0:
            bridge_red += 1
        if role == "white_lacquer" and abs(cx) < 6.0 and abs(cz) < 3.5:
            white_cols += 1
        if role == "copper" and abs(cx) > 6.0 and cy > 13.0 and abs(cz) < 3.0:
            side_karahafu += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert bridge_red >= 120, "Must include crimson arched Shinkyo sacred bridge"
    assert white_cols >= 40, "Yomeimon must feature white gofun-lacquered columns & brackets"
    assert side_karahafu >= 30, "Yomeimon must feature curved east & west side karahafu gables"
    assert max_y > 18.8
