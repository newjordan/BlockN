"""Structural verification and negative damage tests for Todai-ji Shoso-in Treasury."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_azekura_shosoin import AZEKURA_CORNER_STATION, azekura_corner_interlock_specimen
from core.architecture.neon_jp_monuments import builder


def _azekura_corner_stacked(parts, cx, y0, cz, log_h=0.34, courses=6):
    """Verify 6 alternating X/Z triangular-prism logs stack at exact half-course intervals (log_h/2)
    with true interlocking corner overlap across (cx, cz)."""
    if len(parts) != courses:
        return False
    step_y = log_h * 0.5
    for k, (role, m) in enumerate(parts):
        lo, hi = m.bounds
        expected_y0 = y0 + k * step_y
        if not (np.isclose(lo[1], expected_y0, atol=1e-4) and np.isclose(hi[1], expected_y0 + log_h, atol=1e-4)):
            return False
        if k % 2 == 0:
            # X-log extends past corner cx to cx + 0.58 and sits centered on cz (flat inner face at cz + 0.098, apex at cz - 0.182)
            if not (role == "kanawa_a"
                    and np.isclose(hi[0], cx + 0.58, atol=1e-4)
                    and np.isclose(lo[2], cz - 0.28 * 0.65, atol=1e-4)):
                return False
        else:
            # Z-log extends past corner cz to cz - 0.58 and sits centered on cx (apex at cx + 0.182)
            if not (role == "kanawa_b"
                    and np.isclose(lo[2], cz - 0.58, atol=1e-4)
                    and np.isclose(hi[0], cx + 0.28 * 0.65, atol=1e-4)):
                return False
    return True


@pytest.mark.parametrize("course_idx", [0, 1, 2, 3])
@pytest.mark.parametrize("axis", np.eye(3))
def test_azekura_corner_negative_displacement(course_idx, axis):
    ax, ay, az = AZEKURA_CORNER_STATION
    parts = [(r, m.copy()) for r, m in azekura_corner_interlock_specimen(ax, ay, az)]
    assert all(m.is_volume for _, m in parts)
    assert _azekura_corner_stacked(parts, ax, ay, az)
    parts[course_idx][1].apply_translation(0.08 * axis)
    assert not _azekura_corner_stacked(parts, ax, ay, az)


def test_azekura_shosoin_monument_structure():
    counts = Counter()
    max_y = -1e9
    stilts = 0
    chests = 0
    for role, mesh in builder("azekura_shosoin")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "hashira" and lo[1] < 0.6 and hi[1] < 2.5:
            stilts += 1
        if role == "vermilion" and 2.8 < mesh.centroid[1] < 7.0:
            chests += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert stilts == 40, f"Shoso-in must stand on exactly 40 monumental round stilts, found {stilts}"
    assert chests == 18, f"Expected 18 lacquered Silk Road karabitsu chests across 3 vaults, found {chests}"
    assert counts["kanawa_a"] == 3 and counts["kanawa_b"] == 3
    assert max_y > 15.5
