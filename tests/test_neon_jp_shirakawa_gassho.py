"""Structural verification and negative damage tests for Shirakawa-go Gassho-zukuri Farmhouse."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_shirakawa_gassho import GASSHO_APEX_STATION, gassho_apex_truss_joint
from core.architecture.neon_jp_monuments import builder


def _gassho_apex_locked(parts, cx, y_apex, cz, thick_z=0.30):
    """Verify twin praying-hands rafters mate flush on Z=cz, cradle the ridge pole, and align with collar & neso."""
    ra = [m for r, m in parts if r == "kanawa_a"]
    rb = [m for r, m in parts if r == "kanawa_b"]
    spine = [m for r, m in parts if r == "spine"]
    collar = [m for r, m in parts if r == "nuki"]
    nesos = [m for r, m in parts if r == "kusabi"]
    if len(ra) != 1 or len(rb) != 1 or len(spine) != 1 or len(collar) != 1 or len(nesos) != 3:
        return False
    a, b, sp, col = ra[0], rb[0], spine[0], collar[0]
    ht = thick_z / 2.0
    # Half-lap cheeks must touch seamlessly at Z = cz
    if not (np.isclose(a.bounds[0][2], cz - ht, atol=1e-4)
            and np.isclose(a.bounds[1][2], cz, atol=1e-4)
            and np.isclose(b.bounds[0][2], cz, atol=1e-4)
            and np.isclose(b.bounds[1][2], cz + ht, atol=1e-4)):
        return False
    if not (np.isclose(a.centroid[0] + b.centroid[0], 2.0 * cx, atol=1e-4)
            and np.isclose(a.bounds[1][1], b.bounds[1][1], atol=1e-4)):
        return False
    # Ridge pole sits squarely inside the upper V-cradle
    if not (np.isclose(sp.centroid[0], cx, atol=1e-4)
            and np.isclose(sp.bounds[0][1], y_apex + 0.24, atol=1e-4)
            and np.isclose(sp.centroid[2], cz, atol=1e-4)):
        return False
    # Collar tie presses flush against the front face of the A-frame at Z = cz - ht
    if not (np.isclose(col.bounds[1][2], cz - ht, atol=1e-4)
            and np.isclose(col.centroid[0], cx, atol=1e-4)
            and np.isclose(col.centroid[1], y_apex - 1.75, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "spine", "nuki"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_gassho_apex_negative_displacement(target_role, axis):
    gx, gy, gz = GASSHO_APEX_STATION
    parts = [(r, m.copy()) for r, m in gassho_apex_truss_joint(gx, gy, gz)]
    assert all(m.is_volume for _, m in parts)
    assert _gassho_apex_locked(parts, gx, gy, gz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _gassho_apex_locked(parts, gx, gy, gz)


def test_shirakawa_gassho_monument_structure():
    counts = Counter()
    max_y = -1e9
    waterwheel_parts = 0
    loft_decks = set()
    for role, mesh in builder("shirakawa_gassho")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if mesh.centroid[0] > 8.6 and abs(mesh.centroid[2] - 4.2) < 2.2 and hi[1] > 0.5:
            waterwheel_parts += 1
        if role == "board" and abs(mesh.centroid[0]) < 4.0 and lo[1] > 3.0:
            loft_decks.add(round(lo[1], 1))

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert len(loft_decks) == 3, f"Must have 3 nested silkworm attic loft floors, found {loft_decks}"
    assert waterwheel_parts >= 36, "Must include sculpted wooden mountain waterwheel in the stream"
    assert counts["vermilion"] >= 1, "Ground floor must feature glowing sunken irori hearth"
    assert max_y > 15.2
