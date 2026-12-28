"""Structural verification and negative damage tests for Horyu-ji Five-Storey Pagoda."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_horyuji_gojunoto import KUMO_STATION, kumo_hijiki_bracket
from core.architecture.neon_jp_monuments import builder


def _kumo_bracket_seated(parts, x, y, z, side=-1, scale=0.90):
    """Verify daito, lower hijiki, sculpted kumo-hijiki scroll, and upper eave arm stack flush."""
    daito = [m for r, m in parts if r == "masu"]
    kumo = [m for r, m in parts if r == "vermilion"]
    arms = sorted([m for r, m in parts if r == "hijiki"], key=lambda m: m.bounds[0][1])
    if len(daito) != 1 or len(kumo) != 1 or len(arms) != 2:
        return False
    d, km, lo_arm, hi_arm = daito[0], kumo[0], arms[0], arms[1]
    # Daito seats at exact y, centered at (x, z)
    if not (np.isclose(d.bounds[0][1], y, atol=1e-4)
            and np.isclose(d.centroid[0], x, atol=1e-4)
            and np.isclose(d.centroid[2], z, atol=1e-4)):
        return False
    # Lower arm rests flush atop daito
    if not (np.isclose(lo_arm.bounds[0][1], d.bounds[1][1], atol=1e-4)
            and np.isclose(lo_arm.centroid[0], x, atol=1e-4)
            and np.isclose(lo_arm.centroid[2], z, atol=1e-4)):
        return False
    # Cloud-scroll kumo-hijiki rests flush atop lower arm and cantilevers outward to exact reach!
    expected_reach = z + side * 1.12 * scale
    if not (np.isclose(km.bounds[0][1], lo_arm.bounds[1][1], atol=1e-4)
            and np.isclose(km.centroid[0], x, atol=1e-4)
            and np.isclose(km.bounds[0][2] if side < 0 else km.bounds[1][2], expected_reach, atol=1e-3)):
        return False
    # Upper cantilevered eave arm rests flush on top of the outer cloud-tip makito!
    if not (np.isclose(hi_arm.bounds[0][1], y + 1.02 * scale, atol=1e-3)
            and np.isclose(hi_arm.centroid[0], x, atol=1e-4)
            and np.isclose(hi_arm.centroid[2], z + side * 0.96 * scale, atol=1e-3)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["masu", "vermilion", "hijiki"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_kumo_hijiki_negative_displacement(target_role, axis):
    kx, ky, kz = KUMO_STATION
    parts = [(r, m.copy()) for r, m in kumo_hijiki_bracket(kx, ky, kz, -1, scale=0.90, axis="z")]
    assert all(m.is_volume for _, m in parts)
    assert _kumo_bracket_seated(parts, kx, ky, kz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _kumo_bracket_seated(parts, kx, ky, kz)


def test_horyuji_gojunoto_monument_structure():
    counts = Counter()
    max_y = -1e9
    shinbashira_h = 0.0
    kurin_rings = 0
    wind_bells = 0
    for role, mesh in builder("horyuji_gojunoto")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "shinbashira":
            shinbashira_h = hi[1] - lo[1]
        if role == "copper" and 26.5 < mesh.centroid[1] < 32.5 and abs(mesh.centroid[0]) < 0.1:
            kurin_rings += 1
        if role == "copper" and abs(mesh.centroid[0]) > 4.0 and abs(mesh.centroid[2]) > 4.0:
            wind_bells += 1

    total = sum(counts.values())
    assert total >= 5000, f"Expected monumental member count >= 5000, got {total}"
    assert shinbashira_h >= 24.0, "Continuous seismic shinbashira heart pillar must span >= 24m"
    assert kurin_rings >= 9, "Bronze sorin spire must feature all 9 sacred kurin rings"
    assert wind_bells == 20, "All 5 tiers x 4 corners must have hanging bronze wind-bells"
    assert max_y > 35.0
