"""Structural verification and negative damage tests for Ginkaku-ji Silver Pavilion & Sand Garden."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_ginkaku_togudo import SHOIN_CORNER_STATION, shoin_nageshi_corner_joint
from core.architecture.neon_jp_monuments import builder


def _shoin_corner_locked(parts, cx, y_sill, cz, post_w=0.24, rail_h=0.22, rail_t=0.16):
    """Verify orthogonal Nageshi rails wrap flush around the corner column, pinned by Kugikakushi & upper keta tenon."""
    post = [m for r, m in parts if r == "hashira"]
    ra = [m for r, m in parts if r == "kanawa_a"]
    rb = [m for r, m in parts if r == "kanawa_b"]
    keta = [m for r, m in parts if r == "keta"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    if not (len(post) == len(ra) == len(rb) == len(keta) == len(pin) == 1):
        return False
    p, a, b, kt, sn = post[0], ra[0], rb[0], keta[0], pin[0]
    hw = post_w / 2.0
    # South nageshi presses flush on cz - hw; east nageshi presses flush on cx + hw
    if not (np.isclose(a.bounds[1][2], cz - hw, atol=1e-4)
            and np.isclose(a.bounds[0][1], y_sill, atol=1e-4)
            and np.isclose(a.bounds[1][0], cx + hw + rail_t, atol=1e-4)):
        return False
    if not (np.isclose(b.bounds[0][0], cx + hw, atol=1e-4)
            and np.isclose(b.bounds[0][1], y_sill, atol=1e-4)
            and np.isclose(b.bounds[0][2], cz - hw, atol=1e-4)):
        return False
    # Upper keta and shachi_sen lock squarely on the corner column at y_sill + 1.15
    if not (np.isclose(kt.bounds[0][1], y_sill + 1.15, atol=1e-4)
            and np.isclose(kt.bounds[1][0], cx + hw, atol=1e-4)
            and np.isclose(kt.centroid[2], cz, atol=1e-4)):
        return False
    if not (np.isclose(sn.centroid[0], cx, atol=1e-4)
            and np.isclose(sn.centroid[2], cz, atol=1e-4)
            and np.isclose(sn.bounds[0][1], y_sill + 1.22, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "keta", "shachi_sen"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_shoin_nageshi_corner_negative_displacement(target_role, axis):
    sx, sy, sz = SHOIN_CORNER_STATION
    parts = [(r, m.copy()) for r, m in shoin_nageshi_corner_joint(sx, sy, sz)]
    assert all(m.is_volume for _, m in parts)
    assert _shoin_corner_locked(parts, sx, sy, sz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _shoin_corner_locked(parts, sx, sy, sz)


def test_ginkaku_togudo_monument_structure():
    counts = Counter()
    max_y = -1e9
    kogetsudai_rings = 0
    ginshadan_waves = 0
    for role, mesh in builder("ginkaku_togudo")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        cx, cy, cz = mesh.centroid
        if role == "white_lacquer" and abs(cx - 5.6) < 0.3 and abs(cz + 5.8) < 0.3:
            kogetsudai_rings += 1
        if role == "white_lacquer" and cx > 10.0 and 0.43 < cy < 0.60:
            ginshadan_waves += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert kogetsudai_rings == 12, f"Expected 12 sculpted white-sand Kogetsudai rings, got {kogetsudai_rings}"
    assert ginshadan_waves == 26, f"Expected 26 raked Ginshadan sand wave ridges, got {ginshadan_waves}"
    assert max_y > 14.5
