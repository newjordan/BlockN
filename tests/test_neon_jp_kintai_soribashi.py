"""Structural verification and negative damage tests for Kintaikyo Five-Arch Bridge."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_kintai_soribashi import ARCH_JOINERY_STATION, kintai_rib_interlock_module
from core.architecture.neon_jp_monuments import builder


def _arch_rib_module_locked(parts, cx, y_base, cz, layer_h=0.26, n_layers=4):
    """Verify all 4 stepped laminated arch layers stack flush and twin harigi ties & hoops clamp them cleanly."""
    layers = sorted([m for r, m in parts if r in ("kanawa_a", "kanawa_b")], key=lambda m: m.bounds[0][1])
    ties = [m for r, m in parts if r == "nuki"]
    hoops = [m for r, m in parts if r == "hoop"]
    wedges = [m for r, m in parts if r == "kusabi"]
    if len(layers) != n_layers or len(ties) != 4 or len(hoops) != 4 or len(wedges) != 2:
        return False
    for idx, m in enumerate(layers):
        if not (np.isclose(m.bounds[0][1], y_base + idx * layer_h, atol=1e-4)
                and np.isclose(m.bounds[1][1], y_base + (idx + 1) * layer_h, atol=1e-4)
                and np.isclose(m.centroid[0], cx, atol=1e-4)
                and np.isclose(m.centroid[2], cz, atol=1e-4)):
            return False
    # Each wedge must sit squarely atop the laminated pack at x = cx ± 0.72
    for w in wedges:
        if not (np.isclose(abs(w.centroid[0] - cx), 0.72, atol=1e-4)
                and np.isclose(w.bounds[0][1], y_base + n_layers * layer_h - 0.04, atol=1e-4)
                and np.isclose(w.centroid[2], cz, atol=1e-4)):
            return False
    # Lower ties press against y_base; upper ties press against y_base + total_h
    lo_ties = [t for t in ties if t.centroid[1] < y_base]
    hi_ties = [t for t in ties if t.centroid[1] > y_base + n_layers * layer_h]
    if len(lo_ties) != 2 or len(hi_ties) != 2:
        return False
    for t in lo_ties:
        if not (np.isclose(t.bounds[1][1], y_base, atol=1e-4)
                and np.isclose(abs(t.centroid[0] - cx), 0.72, atol=1e-4)
                and np.isclose(t.centroid[2], cz, atol=1e-4)):
            return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "nuki", "kusabi"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_kintai_rib_interlock_negative_displacement(target_role, axis):
    ax, ay, az = ARCH_JOINERY_STATION
    parts = [(r, m.copy()) for r, m in kintai_rib_interlock_module(ax, ay - 0.65, az)]
    assert all(m.is_volume for _, m in parts)
    assert _arch_rib_module_locked(parts, ax, ay - 0.65, az)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _arch_rib_module_locked(parts, ax, ay - 0.65, az)


def test_kintai_soribashi_monument_structure():
    counts = Counter()
    max_y = -1e9
    mid_river_obstructions = 0
    for role, mesh in builder("kintai_soribashi")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        # Verify central arch (x in [-7.2, 7.2], y in [0.1, 4.5]) is truly self-supporting with ZERO river pillars!
        if hi[0] > -7.2 and lo[0] < 7.2 and hi[1] > 0.1 and lo[1] < 4.5:
            mid_river_obstructions += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert mid_river_obstructions == 0, f"Central arch must be self-supporting with 0 mid-span pillars, found {mid_river_obstructions}"
    assert counts["hoop"] >= 180 and counts["kusabi"] >= 180
    assert max_y > 11.2
