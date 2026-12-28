"""Structural verification and negative damage tests for Chuson-ji Konjikido Hall of Gold."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_chusonji_konjikido import GOTENJO_STATION, gotenjo_coffer_ceiling_joint
from core.architecture.neon_jp_monuments import builder


def _gotenjo_coffer_seated(parts, cx, y_grid, cz, rib_h=0.24):
    """Verify orthogonal half-lapped coffer ribs, 4 raden bosses, inlaid coffer & top ceiling board align flush."""
    rx = [m for r, m in parts if r == "kanawa_a"]
    rz = [m for r, m in parts if r == "kanawa_b"]
    bosses = [m for r, m in parts if r == "white_lacquer"]
    cof = [m for r, m in parts if r == "coffer"]
    top = [m for r, m in parts if r == "gold"]
    if not (len(rx) == 2 and len(rz) == 2 and len(bosses) == 4 and len(cof) == 1 and len(top) == 1):
        return False
    hh = rib_h / 2.0
    # X-ribs at [y_grid, y_grid+hh] and Z-ribs at [y_grid+hh, y_grid+rib_h]
    for m in rx:
        if not (np.isclose(m.bounds[0][1], y_grid, atol=1e-4)
                and np.isclose(m.bounds[1][1], y_grid + hh, atol=1e-4)
                and np.isclose(m.centroid[0], cx, atol=1e-4)
                and np.isclose(abs(m.centroid[2] - cz), 0.56, atol=1e-4)):
            return False
    for m in rz:
        if not (np.isclose(m.bounds[0][1], y_grid + hh, atol=1e-4)
                and np.isclose(m.bounds[1][1], y_grid + rib_h, atol=1e-4)
                and np.isclose(m.centroid[2], cz, atol=1e-4)
                and np.isclose(abs(m.centroid[0] - cx), 0.56, atol=1e-4)):
            return False
    # Coffer panel & top gold board stack flush on y_grid + rib_h
    c, t = cof[0], top[0]
    if not (np.isclose(c.bounds[0][1], y_grid + rib_h, atol=1e-4)
            and np.isclose(t.bounds[0][1], y_grid + rib_h + 0.08, atol=1e-4)
            and np.isclose(c.centroid[0], cx, atol=1e-4) and np.isclose(c.centroid[2], cz, atol=1e-4)
            and np.isclose(t.centroid[0], cx, atol=1e-4) and np.isclose(t.centroid[2], cz, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "coffer", "gold"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_gotenjo_coffer_negative_displacement(target_role, axis):
    gx, gy, gz = GOTENJO_STATION
    parts = [(r, m.copy()) for r, m in gotenjo_coffer_ceiling_joint(gx, gy, gz)]
    assert all(m.is_volume for _, m in parts)
    assert _gotenjo_coffer_seated(parts, gx, gy, gz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _gotenjo_coffer_seated(parts, gx, gy, gz)


def test_chusonji_konjikido_monument_structure():
    counts = Counter()
    max_y = -1e9
    pearl_rings = 0
    for role, mesh in builder("chusonji_konjikido")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "white_lacquer" and abs(abs(mesh.centroid[0]) - 1.65) < 0.1 and abs(abs(mesh.centroid[2]) - 1.65) < 0.1:
            pearl_rings += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert pearl_rings == 24, f"4 Maki-bashira columns x 6 raden pearl rings = 24, got {pearl_rings}"
    assert counts["gold"] >= 1000, "Konjikido must be sheathed predominantly in gleaming gold leaf"
    assert max_y > 12.8
