"""Structural verification and negative damage tests for Izumo Taisha Grand Sanctuary."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_izumo_taisha import CHIGI_STATION, chigi_ridge_cross_joint
from core.architecture.neon_jp_monuments import builder


def _chigi_half_lap_locked(parts, cx, y_ridge, cz, thick_z=0.42):
    """Verify twin Chigi forked rafters mate flush along the Z=cz half-lap plane and the draw-pin locks their crossing."""
    ca = [m for r, m in parts if r == "kanawa_a"]
    cb = [m for r, m in parts if r == "kanawa_b"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    ridge = [m for r, m in parts if r == "spine"]
    if len(ca) != 1 or len(cb) != 1 or len(pin) != 1 or len(ridge) != 1:
        return False
    a, b, p, sp = ca[0], cb[0], pin[0], ridge[0]
    ht = thick_z / 2.0
    # Complementary Z-half-lap cheeks must touch seamlessly at Z = cz!
    if not (np.isclose(a.bounds[0][2], cz - ht, atol=1e-4)
            and np.isclose(a.bounds[1][2], cz, atol=1e-4)
            and np.isclose(b.bounds[0][2], cz, atol=1e-4)
            and np.isclose(b.bounds[1][2], cz + ht, atol=1e-4)):
        return False
    # Exact symmetry in X and identical vertical extent of the crossed forks
    if not (np.isclose(a.bounds[0][1], b.bounds[0][1], atol=1e-4)
            and np.isclose(a.bounds[1][1], b.bounds[1][1], atol=1e-4)
            and np.isclose(a.centroid[0] + b.centroid[0], 2.0 * cx, atol=1e-4)):
        return False
    # Draw-pin must pierce squarely through BOTH cheeks centered at (cx, y_ridge, cz)
    if not (np.isclose(p.centroid[0], cx, atol=1e-4)
            and np.isclose(p.centroid[1], y_ridge, atol=1e-4)
            and np.isclose(p.centroid[2], cz, atol=1e-4)
            and p.bounds[0][2] < cz - ht and p.bounds[1][2] > cz + ht):
        return False
    # Ridge cradle must seat cleanly directly beneath the crossing pin
    if not (np.isclose(sp.centroid[0], cx, atol=1e-4)
            and np.isclose(sp.bounds[1][1], y_ridge - 0.14, atol=1e-4)
            and np.isclose(sp.centroid[2], cz, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "shachi_sen", "spine"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_chigi_half_lap_negative_displacement(target_role, axis):
    cx, cy, cz = CHIGI_STATION
    parts = [(r, m.copy()) for r, m in chigi_ridge_cross_joint(cx, cy, cz)]
    assert all(m.is_volume for _, m in parts)
    assert _chigi_half_lap_locked(parts, cx, cy, cz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _chigi_half_lap_locked(parts, cx, cy, cz)


def test_izumo_taisha_monument_structure():
    counts = Counter()
    max_y = -1e9
    shin_h = 0.0
    stair_treads = 0
    shimenawa_segs = 0
    for role, mesh in builder("izumo_taisha")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "shinbashira":
            shin_h = hi[1] - lo[1]
        if role == "tread" and mesh.centroid[0] > 0.5 and mesh.centroid[2] < -7.0:
            stair_treads += 1
        if role == "screen" and mesh.centroid[2] < -16.5:
            shimenawa_segs += 1

    total = sum(counts.values())
    assert total >= 3200, f"Expected monumental member count >= 3200, got {total}"
    assert shin_h >= 19.5, "Sacred central Shin-no-mihashira heart pillar must rise >= 19.5m"
    assert stair_treads == 15, "Asymmetric east-bay Kizahashi stairway must have 15 steps"
    assert shimenawa_segs == 16, "Front Hachiasu-mon gate must feature giant braided Shimenawa rope"
    assert counts["kanawa_a"] == 2 and counts["kanawa_b"] == 2 and counts["shachi_sen"] == 2
    assert max_y > 24.5
