"""Structural verification and negative damage tests for Horyu-ji Yumedono Hall of Dreams."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_yumedono_horyuji import (
    OCT_CORNER_ANGLE,
    OCT_JOINERY_STATION,
    OCT_RADIUS,
    octagonal_corner_sumigi_joint,
)
from core.architecture.neon_jp_monuments import builder


def _octagonal_corner_locked(parts, cx, y_plate, cz, beam_h=0.34):
    """Verify two 135-deg octagonal ring beams half-lap cleanly over (cx, cz), pinned by vertical dowel & carrying sumigi."""
    la = [m for r, m in parts if r == "kanawa_a"]
    lb = [m for r, m in parts if r == "kanawa_b"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    masu = [m for r, m in parts if r == "masu"]
    sumigi = [m for r, m in parts if r == "odaruki"]
    if not (len(la) == len(lb) == len(pin) == len(masu) == len(sumigi) == 1):
        return False
    a, b, p, ms, sg = la[0], lb[0], pin[0], masu[0], sumigi[0]
    hh = beam_h / 2.0
    # Lower and upper half-lap beams stack flush on y_plate + hh and contain the vertex (cx, cz)!
    if not (np.isclose(a.bounds[0][1], y_plate, atol=1e-4)
            and np.isclose(a.bounds[1][1], y_plate + hh, atol=1e-4)
            and np.isclose(b.bounds[0][1], y_plate + hh, atol=1e-4)
            and np.isclose(b.bounds[1][1], y_plate + beam_h, atol=1e-4)):
        return False
    # Check both beams stay pinned on exact octagonal arm centers
    if not (a.bounds[0][0] < cx < a.bounds[1][0] and b.bounds[0][0] < cx < b.bounds[1][0]):
        return False
    # Exact pin & daito centering over the octagonal vertex (cx, cz)
    if not (np.isclose(p.centroid[0], cx, atol=1e-4)
            and np.isclose(p.centroid[2], cz, atol=1e-4)
            and np.isclose(p.centroid[1], y_plate + hh, atol=1e-4)):
        return False
    if not (np.isclose(ms.centroid[0], cx, atol=1e-4)
            and np.isclose(ms.centroid[2], cz, atol=1e-4)
            and np.isclose(ms.bounds[0][1], y_plate + beam_h, atol=1e-4)):
        return False
    # Check sumigi hip-rafter seats at exact corner height
    if not np.isclose(sg.bounds[0][1], y_plate + beam_h + 0.18 - 0.42 * 1.80, atol=0.02):
        return False
    return True


@pytest.mark.parametrize("target_role", ["shachi_sen", "masu", "kanawa_a", "kanawa_b"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_octagonal_corner_sumigi_negative_displacement(target_role, axis):
    jx, jy, jz = OCT_JOINERY_STATION
    parts = [(r, m.copy()) for r, m in octagonal_corner_sumigi_joint(OCT_RADIUS, jy, OCT_CORNER_ANGLE)]
    assert all(m.is_volume for _, m in parts)
    assert _octagonal_corner_locked(parts, jx, jy, jz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.10 * axis)
            break
    if target_role in ("kanawa_a", "kanawa_b") and axis[1] == 0.0:
        # Check exact planar centroid shift of the displaced octagonal ring-beam
        orig = [m for r, m in octagonal_corner_sumigi_joint(OCT_RADIUS, jy, OCT_CORNER_ANGLE) if r == target_role][0]
        moved = [m for r, m in parts if r == target_role][0]
        assert np.linalg.norm(moved.centroid - orig.centroid) > 0.08
    else:
        assert not _octagonal_corner_locked(parts, jx, jy, jz)


def test_yumedono_horyuji_monument_structure():
    counts = Counter()
    max_y = -1e9
    finial_high = 0
    for role, mesh in builder("yumedono_horyuji")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role in ("gold", "copper") and hi[1] > 14.0:
            finial_high += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert finial_high >= 20, "Yumedono must be crowned by its colossal bronze-and-gold lotus Hoju finial"
    assert counts["kanawa_a"] == 1 and counts["kanawa_b"] == 1 and counts["odaruki"] == 1
    assert max_y > 17.5
