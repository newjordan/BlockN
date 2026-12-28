"""Structural verification and negative damage tests for Osaka Castle Golden-Tiger Keep."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_osaka_tenshu import SUMI_KETA_STATION, sumi_keta_corner_joint
from core.architecture.neon_jp_monuments import builder


def _sumi_keta_locked(parts, cx, y_plate, cz, w=0.36, h=0.42):
    """Verify 90-deg corner half-lap beams, vertical locking dowel, & 45-deg diagonal hiuchi-bari brace align flush."""
    la = [m for r, m in parts if r == "kanawa_a"]
    lb = [m for r, m in parts if r == "kanawa_b"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    diag = [m for r, m in parts if r == "kusabi"]
    if not (len(la) == len(lb) == len(pin) == len(diag) == 1):
        return False
    a, b, p, dg = la[0], lb[0], pin[0], diag[0]
    hw, hh = w / 2.0, h / 2.0
    if not (np.isclose(a.bounds[0][1], y_plate, atol=1e-4)
            and np.isclose(a.bounds[1][1], y_plate + hh, atol=1e-4)
            and np.isclose(a.centroid[2], cz, atol=1e-4)
            and np.isclose(a.bounds[1][0], cx + hw + 0.28, atol=1e-4)):
        return False
    if not (np.isclose(b.bounds[0][1], y_plate + hh, atol=1e-4)
            and np.isclose(b.bounds[1][1], y_plate + h, atol=1e-4)
            and np.isclose(b.centroid[0], cx, atol=1e-4)
            and np.isclose(b.bounds[0][2], cz - hw - 0.28, atol=1e-4)):
        return False
    if not (np.isclose(p.centroid[0], cx, atol=1e-4)
            and np.isclose(p.centroid[2], cz, atol=1e-4)
            and np.isclose(p.bounds[0][1], y_plate - 0.20, atol=1e-4)):
        return False
    if not (np.isclose(dg.bounds[0][1], y_plate + 0.06, atol=1e-4)
            and np.isclose(dg.centroid[0], cx - 0.765, atol=0.02)
            and np.isclose(dg.centroid[2], cz + 0.765, atol=0.02)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "shachi_sen", "kusabi"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_sumi_keta_corner_negative_displacement(target_role, axis):
    sx, sy, sz = SUMI_KETA_STATION
    parts = [(r, m.copy()) for r, m in sumi_keta_corner_joint(sx, sy, sz)]
    assert all(m.is_volume for _, m in parts)
    assert _sumi_keta_locked(parts, sx, sy, sz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _sumi_keta_locked(parts, sx, sy, sz)


def test_osaka_tenshu_monument_structure():
    counts = Counter()
    max_y = -1e9
    black_gold_top = 0
    for role, mesh in builder("osaka_tenshu")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "gold" and 28.5 < mesh.centroid[1] < 32.8 and abs(mesh.centroid[0]) < 6.0:
            black_gold_top += 1

    total = sum(counts.values())
    assert total >= 8000, f"Expected monumental member count >= 8000, got {total}"
    assert black_gold_top >= 40, "Top watchtower must feature gleaming gold tiger/crane frieze & veranda"
    assert counts["copper"] >= 2500 and counts["white_lacquer"] >= 150
    assert max_y > 41.0
