"""Structural verification and negative damage tests for Kiyomizu-dera Butai Stage."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_kiyomizu_butai import KAKEZUKURI_STATION, kakezukuri_cross_joint
from core.architecture.neon_jp_monuments import builder


def _kakezukuri_locked(parts, cx, y_x, cz, post_w=0.56, tie_h=0.34, tie_t=0.20, z_offset_y=0.44):
    """Verify both orthogonal through-ties sit cleanly in their stacked mortises and both wedges engage above them."""
    tie_x = [m for r, m in parts if r == "kanawa_a"]
    tie_z = [m for r, m in parts if r == "kanawa_b"]
    wedges = sorted([m for r, m in parts if r == "kusabi"], key=lambda m: m.bounds[0][1])
    if len(tie_x) != 1 or len(tie_z) != 1 or len(wedges) != 2:
        return False
    tx, tz = tie_x[0], tie_z[0]
    wx, wz = wedges
    ht = tie_t / 2.0
    y_z = y_x + z_offset_y
    # X-tie must sit squarely in lower mortise
    if not (np.isclose(tx.bounds[0][1], y_x, atol=1e-4)
            and np.isclose(tx.bounds[1][1], y_x + tie_h, atol=1e-4)
            and np.isclose(tx.bounds[0][2], cz - ht, atol=1e-4)
            and np.isclose(tx.bounds[1][2], cz + ht, atol=1e-4)
            and np.isclose(tx.centroid[0], cx, atol=1e-4)):
        return False
    # Z-tie must sit squarely in upper orthogonal mortise
    if not (np.isclose(tz.bounds[0][1], y_z, atol=1e-4)
            and np.isclose(tz.bounds[1][1], y_z + tie_h, atol=1e-4)
            and np.isclose(tz.bounds[0][0], cx - ht, atol=1e-4)
            and np.isclose(tz.bounds[1][0], cx + ht, atol=1e-4)
            and np.isclose(tz.centroid[2], cz, atol=1e-4)):
        return False
    # Lower wedge seats directly atop X-tie inside pillar; upper wedge seats directly atop Z-tie
    if not (np.isclose(wx.bounds[0][1], y_x + tie_h, atol=1e-4)
            and np.isclose(wx.centroid[0], cx, atol=0.03)
            and np.isclose(wx.centroid[2], cz, atol=1e-4)):
        return False
    if not (np.isclose(wz.bounds[0][1], y_z + tie_h, atol=1e-4)
            and np.isclose(wz.centroid[0], cx, atol=1e-4)
            and np.isclose(wz.centroid[2], cz, atol=0.03)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "kusabi"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_kakezukuri_3axis_joint_negative_displacement(target_role, axis):
    kx, ky, kz = KAKEZUKURI_STATION
    parts = [(r, m.copy()) for r, m in kakezukuri_cross_joint(kx, ky, kz, 0.45, 12.05)]
    assert all(m.is_volume for _, m in parts)
    assert _kakezukuri_locked(parts, kx, ky, kz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _kakezukuri_locked(parts, kx, ky, kz)


def test_kiyomizu_butai_monument_structure():
    counts = Counter()
    max_y = -1e9
    tall_scaffold_pillars = 0
    for role, mesh in builder("kiyomizu_butai")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "hashira" and lo[2] < -9.5 and (hi[1] - lo[1]) > 10.0:
            tall_scaffold_pillars += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert tall_scaffold_pillars >= 6, "Must have tall >=10m kakezukuri cliff pillars along the front row"
    assert counts["kusabi"] >= 80, "Kakezukuri scaffold must be locked by hardwood kusabi wedges"
    assert counts["kanawa_a"] == 1 and counts["kanawa_b"] == 1
    assert max_y > 28.5
