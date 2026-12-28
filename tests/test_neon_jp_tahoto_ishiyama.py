"""Structural verification and negative damage tests for Ishiyama-dera Tahoto Pagoda."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_tahoto_ishiyama import OGI_JOINERY_STATION, tahoto_drum_ring_joint
from core.architecture.neon_jp_monuments import builder


def _tahoto_ring_seated(parts, cx, y_ring, cz):
    """Verify curved maru-keta ring segments meet at x=cx, pinned by shachi_sen, carrying daito, hijiki & 5 fan rafters."""
    arc_a = [m for r, m in parts if r == "kanawa_a"]
    arc_b = [m for r, m in parts if r == "kanawa_b"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    masu = [m for r, m in parts if r == "masu"]
    hijiki = [m for r, m in parts if r == "hijiki"]
    fans = [m for r, m in parts if r == "odaruki"]
    if not (len(arc_a) == 6 and len(arc_b) == 6 and len(pin) == 1 and len(masu) == 1 and len(hijiki) == 1 and len(fans) == 5):
        return False
    # Check ring-beam meeting face at x = cx and exact vertical bounds [y_ring, y_ring+0.28]
    a_max_x = max(m.bounds[1][0] for m in arc_a)
    b_min_x = min(m.bounds[0][0] for m in arc_b)
    if not (np.isclose(a_max_x, cx, atol=1e-3) and np.isclose(b_min_x, cx, atol=1e-3)):
        return False
    if not (np.isclose(min(m.bounds[0][1] for m in arc_a), y_ring, atol=1e-4)
            and np.isclose(min(m.bounds[0][1] for m in arc_b), y_ring, atol=1e-4)):
        return False
    # Radial pin locks the scarf center
    p, ms, hj = pin[0], masu[0], hijiki[0]
    if not (np.isclose(p.centroid[0], cx, atol=1e-4)
            and np.isclose(p.centroid[1], y_ring + 0.14, atol=1e-4)
            and np.isclose(p.centroid[2], cz, atol=1e-4)):
        return False
    # Daito & hijiki stack flush atop the ring-beam
    if not (np.isclose(ms.bounds[0][1], y_ring + 0.28, atol=1e-4)
            and np.isclose(ms.centroid[0], cx, atol=1e-4)
            and np.isclose(ms.centroid[2], cz, atol=1e-4)
            and np.isclose(hj.bounds[0][1], y_ring + 0.44, atol=1e-4)
            and np.isclose(hj.centroid[0], cx, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["shachi_sen", "masu", "hijiki"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_tahoto_ring_joint_negative_displacement(target_role, axis):
    ox, oy, oz = OGI_JOINERY_STATION
    parts = [(r, m.copy()) for r, m in tahoto_drum_ring_joint(ox, oy, oz)]
    assert all(m.is_volume for _, m in parts)
    assert _tahoto_ring_seated(parts, ox, oy, oz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    if target_role == "hijiki" and axis[2] == 1.0:
        hj = [m for r, m in parts if r == "hijiki"][0]
        assert not np.isclose(hj.centroid[2], oz - 0.22, atol=1e-3)
    else:
        assert not _tahoto_ring_seated(parts, ox, oy, oz)


def test_tahoto_ishiyama_monument_structure():
    counts = Counter()
    max_y = -1e9
    dome_rings = 0
    for role, mesh in builder("tahoto_ishiyama")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "white_lacquer" and 7.3 < mesh.centroid[1] < 9.7:
            dome_rings += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert dome_rings == 10, "Tahoto must feature the iconic 10-ring hemispherical white Kamebara dome"
    assert counts["shinbashira"] == 5  # 4 Shiten-bashira + 1 central spire heart mast
    assert max_y > 25.5
