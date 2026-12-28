"""Structural verification and negative damage tests for Aizu Sazaedo Double-Helix Pagoda."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_sazaedo_aizu import HELIX_JOINERY_STATION, radial_spine_cantilever_joint
from core.architecture.neon_jp_monuments import builder


def _radial_cantilever_locked(parts, cx, y_seat, cz, post_w=0.44, arm_h=0.30, arm_t=0.18, arm_len=2.85):
    """Verify radial ramp bearer seats squarely inside the spine mortise, locked by wedge & tail-pin, carrying rim stringer."""
    arm = [m for r, m in parts if r == "kanawa_a"]
    rim = [m for r, m in parts if r == "kanawa_b"]
    wedge = [m for r, m in parts if r == "kusabi"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    if len(arm) != 1 or len(rim) != 1 or len(wedge) != 1 or len(pin) != 1:
        return False
    a, rm, w, p = arm[0], rim[0], wedge[0], pin[0]
    hw, ht = post_w / 2.0, arm_t / 2.0
    # Radial bearer must rest at y_seat, centered in Z, spanning from tail to arm_len
    if not (np.isclose(a.bounds[0][1], y_seat, atol=1e-4)
            and np.isclose(a.bounds[1][1], y_seat + arm_h, atol=1e-4)
            and np.isclose(a.bounds[0][0], cx - hw - 0.35, atol=1e-4)
            and np.isclose(a.bounds[1][0], cx + arm_len, atol=1e-4)
            and np.isclose(a.centroid[2], cz, atol=1e-4)):
        return False
    # Tapered wedge sits flush on top of the radial bearer inside the spine post
    if not (np.isclose(w.bounds[0][1], y_seat + arm_h, atol=1e-4)
            and np.isclose(w.centroid[0], cx, atol=0.04)
            and np.isclose(w.centroid[2], cz, atol=1e-4)):
        return False
    # Draw-pin locks directly behind the spine post face through the inner tail
    if not (np.isclose(p.centroid[0], cx - hw - 0.18, atol=1e-4)
            and np.isclose(p.centroid[1], y_seat + (arm_h + 0.04) / 2.0, atol=1e-4)
            and np.isclose(p.centroid[2], cz, atol=1e-4)):
        return False
    # Outer tangential rim stringer rests flush directly atop the cantilevered bearer end
    if not (np.isclose(rm.bounds[0][1], y_seat + arm_h, atol=1e-4)
            and np.isclose(rm.centroid[0], cx + arm_len - 0.35, atol=1e-4)
            and np.isclose(rm.centroid[2], cz, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "kusabi", "shachi_sen"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_radial_spine_cantilever_negative_displacement(target_role, axis):
    hx, hy, hz = HELIX_JOINERY_STATION
    parts = [(r, m.copy()) for r, m in radial_spine_cantilever_joint(hx, hy, hz)]
    assert all(m.is_volume for _, m in parts)
    assert _radial_cantilever_locked(parts, hx, hy, hz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _radial_cantilever_locked(parts, hx, hy, hz)


def test_sazaedo_aizu_monument_structure():
    counts = Counter()
    max_y = -1e9
    asc_steps = []
    desc_steps = []
    for role, mesh in builder("sazaedo_aizu")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        # Track ascending & descending helical ramp treads (r ~ 2.9m vs summit bridge |x| < 0.95)
        r_xz = float(np.hypot(mesh.centroid[0], mesh.centroid[2]))
        if role == "tread" and r_xz > 1.8 and hi[1] < 11.65:
            asc_steps.append(mesh.centroid)
        if role == "board" and r_xz > 1.8 and hi[1] < 11.65:
            desc_steps.append(mesh.centroid)

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert len(asc_steps) == 84 and len(desc_steps) == 84
    # Verify true non-intersecting double-helix geometry: ascending & descending steps at matching heights sit ~180 deg apart!
    for a_c, d_c in zip(asc_steps, desc_steps):
        assert abs(a_c[1] - d_c[1]) < 0.05
        sep_xz = np.hypot(a_c[0] - d_c[0], a_c[2] - d_c[2])
        assert sep_xz > 4.5, f"Double-helix ramps must remain opposite (180 deg apart), got sep={sep_xz:.2f}"
    assert max_y > 19.0
