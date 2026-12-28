"""Structural verification and negative damage tests for Himeji White Heron Castle."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_himeji_shirasagi import OKKAKE_STATION, okkake_daisen_tsugi_vertical
from core.architecture.neon_jp_monuments import builder


def _okkake_scarf_locked(parts, cx, cy, cz, width=0.72, depth=0.72, lap_half=0.92):
    """Verify lower & upper rabbeted oblique mast halves overlap identically in the lap zone
    and both transverse shachi_sen draw-pins pierce squarely across the scarf."""
    lo_m = [m for r, m in parts if r == "kanawa_a"]
    hi_m = [m for r, m in parts if r == "kanawa_b"]
    pins = sorted([m for r, m in parts if r == "shachi_sen"], key=lambda m: m.centroid[1])
    if len(lo_m) != 1 or len(hi_m) != 1 or len(pins) != 2:
        return False
    a, b = lo_m[0], hi_m[0]
    hw, hd = width / 2.0, depth / 2.0
    # Shared X and Z shaft cross-section
    for m in (a, b):
        if not (np.isclose(m.bounds[0][0], cx - hw, atol=1e-4)
                and np.isclose(m.bounds[1][0], cx + hw, atol=1e-4)
                and np.isclose(m.bounds[0][2], cz - hd, atol=1e-4)
                and np.isclose(m.bounds[1][2], cz + hd, atol=1e-4)):
            return False
    # Exact vertical lap zone overlap [cy - lap_half, cy + lap_half]
    if not (np.isclose(a.bounds[1][1], cy + lap_half, atol=1e-4)
            and np.isclose(b.bounds[0][1], cy - lap_half, atol=1e-4)):
        return False
    # Both transverse draw-pins must pierce full width & exact symmetric lap heights
    for p, dy_p in zip(pins, (-lap_half * 0.42, lap_half * 0.42)):
        if not (np.isclose(p.centroid[0], cx, atol=1e-4)
                and np.isclose(p.centroid[1], cy + dy_p, atol=1e-4)
                and np.isclose(p.centroid[2], cz, atol=1e-4)
                and p.bounds[0][0] < cx - hw and p.bounds[1][0] > cx + hw):
            return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "shachi_sen"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_okkake_daisen_tsugi_negative_displacement(target_role, axis):
    ox, oy, oz = OKKAKE_STATION
    parts = [(r, m.copy()) for r, m in okkake_daisen_tsugi_vertical(ox, oy, oz, 4.5, 31.8)]
    assert all(m.is_volume for _, m in parts)
    assert _okkake_scarf_locked(parts, ox, oy, oz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _okkake_scarf_locked(parts, ox, oy, oz)


def test_himeji_shirasagi_monument_structure():
    counts = Counter()
    max_y = -1e9
    east_keep = 0
    inui_keep = 0
    west_keep = 0
    for role, mesh in builder("himeji_shirasagi")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        cx, cy, cz = mesh.centroid
        if cx > 16.0 and cy > 11.0:
            east_keep += 1
        if cx < -15.0 and cz > -2.0 and cy > 11.0:
            inui_keep += 1
        if cx < -15.0 and cz < -11.0 and cy > 11.0:
            west_keep += 1

    total = sum(counts.values())
    assert total >= 8000, f"Expected monumental member count >= 8000, got {total}"
    assert east_keep >= 300 and inui_keep >= 300 and west_keep >= 300
    assert counts["white_lacquer"] >= 500, "Himeji Shirasagi-jo must be clad in pure-white shikkui plaster"
    assert counts["kanawa_a"] == 1 and counts["kanawa_b"] == 1 and counts["shachi_sen"] == 2
    assert max_y > 37.5
