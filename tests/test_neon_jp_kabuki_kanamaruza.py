"""Structural verification and negative damage tests for Konpira Kanamaruza Kabuki Playhouse."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_kabuki_kanamaruza import MAWARI_HUB_STATION, mawari_butai_pivot_hub
from core.architecture.neon_jp_monuments import builder


def _mawari_hub_aligned(parts, cx, y_hub, cz, y_cellar=-2.20):
    """Verify oak pivot axle, crossed carrier girders, dual clamping hoops, and 4 locking wedges align concentrically."""
    axle = [m for r, m in parts if r == "shinbashira"]
    ga = [m for r, m in parts if r == "kanawa_a"]
    gb = [m for r, m in parts if r == "kanawa_b"]
    hoops = sorted([m for r, m in parts if r == "hoop"], key=lambda m: m.bounds[0][1])
    wedges = [m for r, m in parts if r == "kusabi"]
    if not (len(axle) == 1 and len(ga) == 1 and len(gb) == 1 and len(hoops) == 2 and len(wedges) == 4):
        return False
    ax, a, b = axle[0], ga[0], gb[0]
    # Axle sits concentrically at (cx, cz) directly on the granite thrust bearing stone
    if not (np.isclose(ax.centroid[0], cx, atol=1e-4)
            and np.isclose(ax.centroid[2], cz, atol=1e-4)
            and np.isclose(ax.bounds[0][1], y_cellar + 0.45, atol=1e-4)):
        return False
    # Crossed carrier girders stack flush on each other concentrically at (cx, cz)
    if not (np.isclose(a.bounds[0][1], y_hub, atol=1e-4)
            and np.isclose(a.bounds[1][1], y_hub + 0.34, atol=1e-4)
            and np.isclose(a.centroid[0], cx, atol=1e-4)
            and np.isclose(a.centroid[2], cz, atol=1e-4)):
        return False
    if not (np.isclose(b.bounds[0][1], y_hub + 0.34, atol=1e-4)
            and np.isclose(b.bounds[1][1], y_hub + 0.68, atol=1e-4)
            and np.isclose(b.centroid[0], cx, atol=1e-4)
            and np.isclose(b.centroid[2], cz, atol=1e-4)):
        return False
    # Lower and upper clamping hoops bracket [y_hub, y_hub+0.68] cleanly
    if not (np.isclose(hoops[0].bounds[1][1], y_hub, atol=1e-4)
            and np.isclose(hoops[1].bounds[0][1], y_hub + 0.68, atol=1e-4)
            and np.isclose(hoops[0].centroid[0], cx, atol=1e-4)
            and np.isclose(hoops[0].centroid[2], cz, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["shinbashira", "kanawa_a", "kanawa_b", "hoop"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_mawari_butai_hub_negative_displacement(target_role, axis):
    mx, my, mz = MAWARI_HUB_STATION
    parts = [(r, m.copy()) for r, m in mawari_butai_pivot_hub(mx, my, mz)]
    assert all(m.is_volume for _, m in parts)
    assert _mawari_hub_aligned(parts, mx, my, mz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _mawari_hub_aligned(parts, mx, my, mz)


def test_kabuki_kanamaruza_monument_structure():
    counts = Counter()
    min_y = 1e9
    max_y = -1e9
    naraku_parts = 0
    yagura_parts = 0
    for role, mesh in builder("kabuki_kanamaruza")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        min_y = min(min_y, lo[1])
        max_y = max(max_y, hi[1])
        if mesh.centroid[1] < -0.1 and mesh.centroid[2] > 3.0:
            naraku_parts += 1
        if mesh.centroid[2] < -14.0 and hi[1] > 6.5:
            yagura_parts += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert naraku_parts >= 40, "Must include subterranean Naraku cellar & Mawari-butai turntable wheel"
    assert yagura_parts >= 25, "Must include iconic striped Edo Yagura drum tower over entrance"
    assert min_y < -2.2 and max_y > 16.5
