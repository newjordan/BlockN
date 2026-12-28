"""Structural verification and negative damage tests for Sanjusangendo 33-Bay Hall."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_sanjusangendo_hall import KAERUMATA_STATION, koryo_kaerumata_truss_joint
from core.architecture.neon_jp_monuments import builder


def _kaerumata_truss_seated(parts, cx, y_beam, cz, beam_h=0.56):
    """Verify cambered Koryo rainbow beam, sculpted Kaerumata frog-leg strut, daito, hijiki & spine stack flush."""
    koryo = [m for r, m in parts if r == "kanawa_a"]
    kaeru = [m for r, m in parts if r == "kanawa_b"]
    daito = [m for r, m in parts if r == "masu"]
    hijiki = [m for r, m in parts if r == "hijiki"]
    spine = [m for r, m in parts if r == "spine"]
    if not (len(koryo) == len(kaeru) == len(daito) == len(hijiki) == len(spine) == 1):
        return False
    ko, ka, da, hi, sp = koryo[0], kaeru[0], daito[0], hijiki[0], spine[0]
    y_seat = y_beam + beam_h + 0.36
    # Koryo rainbow beam base & crown alignment
    if not (np.isclose(ko.bounds[0][1], y_beam, atol=1e-4)
            and np.isclose(ko.bounds[1][1], y_seat, atol=1e-4)
            and np.isclose(ko.centroid[0], cx, atol=1e-4)
            and np.isclose(ko.centroid[2], cz, atol=1e-4)):
        return False
    # Sculpted Kaerumata seats squarely atop Koryo crown and rises 0.92 m to y_cap
    y_cap = y_seat + 0.92
    if not (np.isclose(ka.bounds[1][1], y_cap, atol=1e-4)
            and np.isclose(ka.centroid[0], cx, atol=1e-4)
            and np.isclose(ka.centroid[2], cz, atol=1e-4)):
        return False
    # Daito, hijiki, and longitudinal spine stack flush on top of Kaerumata
    if not (np.isclose(da.bounds[0][1], y_cap, atol=1e-4)
            and np.isclose(hi.bounds[0][1], da.bounds[1][1], atol=1e-4)
            and np.isclose(sp.bounds[0][1], y_cap + 0.50, atol=1e-4)
            and np.isclose(da.centroid[0], cx, atol=1e-4)
            and np.isclose(da.centroid[2], cz, atol=1e-4)
            and np.isclose(sp.centroid[0], cx, atol=1e-4)
            and np.isclose(sp.centroid[2], cz, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "masu", "spine"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_kaerumata_truss_negative_displacement(target_role, axis):
    kx, ky, kz = KAERUMATA_STATION
    parts = [(r, m.copy()) for r, m in koryo_kaerumata_truss_joint(kx, ky, kz)]
    assert all(m.is_volume for _, m in parts)
    assert _kaerumata_truss_seated(parts, kx, ky, kz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _kaerumata_truss_seated(parts, kx, ky, kz)


def test_sanjusangendo_hall_monument_structure():
    counts = Counter()
    max_x = -1e9
    min_x = 1e9
    kannon_pedestals = 0
    for role, mesh in builder("sanjusangendo_hall")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_x = max(max_x, hi[0])
        min_x = min(min_x, lo[0])
        if role == "lotus" and abs(mesh.centroid[0]) > 6.0:
            kannon_pedestals += 1

    total = sum(counts.values())
    assert total >= 5000, f"Expected monumental member count >= 5000, got {total}"
    assert (max_x - min_x) > 120.0, "33-bay Sanjusangendo precinct must span over 120m"
    assert kannon_pedestals == 220, f"Expected 220 standing golden Kannon pedestals, got {kannon_pedestals}"
    assert counts["kanawa_a"] == 1 and counts["kanawa_b"] == 1
