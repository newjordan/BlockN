"""Structural & negative damage tests for Durham Cathedral Anglo-Norman Ribbed Nave."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_durham_nave as dn
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("durham_nave")())


def test_registry_and_watertight_members():
    assert "durham_nave" in STREAMS
    parts = _collect()
    assert len(parts) >= 5500, f"Expected monumental member count >= 5500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "carving", "vault", "lead", "buttress", "glass_blue", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["gold"] >= 5, f"Missing/sparse role gold: {counts['gold']}"


def test_crossing_tower_and_incised_drum_piers():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 67.0, "Central Perpendicular crossing tower & pinnacles should soar above 67 m"
    # Verify incised carving ribs wrapping all 6 colossal drum piers at BAY_ZS[1, 3, 5] = (-13, -3, +7)!
    for zd in (-13.0, -3.0, 7.0):
        carv = [
            m for r, m in parts
            if r == "carving" and 2.0 <= m.centroid[1] <= 7.2 and abs(m.centroid[2] - zd) < 1.3 and 4.0 <= abs(m.centroid[0]) <= 6.8
        ]
        assert len(carv) >= 60, f"Expected rich 3D incised geometric ribs on drum piers at z={zd}, got {len(carv)}"


def _durham_structurally_sound(parts):
    """Verify hidden quadrant proto-flying arches, incised drum piers, and twin West Towers + Central Lantern."""
    # 1. Hidden quadrant proto-flying arches inside the aisle gallery loft (|x| in 6.2..10.2, y in 12..17.5)
    quadrants = [
        m for r, m in parts
        if r == "carving" and 12.0 <= m.centroid[1] <= 17.5 and 6.2 <= abs(m.centroid[0]) <= 10.2 and -18.5 <= m.centroid[2] <= 12.5
    ]
    if len(quadrants) < 40:
        return False
    # 2. Incised chevron drum piers at z = -3.0
    chevrons = [
        m for r, m in parts
        if r == "carving" and 2.0 <= m.centroid[1] <= 7.2 and abs(m.centroid[2] + 3.0) < 1.3 and 4.0 <= abs(m.centroid[0]) <= 6.8
    ]
    if len(chevrons) < 60:
        return False
    # 3. Twin West Towers above y = 40 m on both -X and +X at z < -16
    wt_l = [m for r, m in parts if m.centroid[1] >= 40.0 and m.centroid[2] < -16.0 and m.centroid[0] < -4.0]
    wt_r = [m for r, m in parts if m.centroid[1] >= 40.0 and m.centroid[2] < -16.0 and m.centroid[0] > 4.0]
    if len(wt_l) < 6 or len(wt_r) < 6:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _durham_structurally_sound(parts)

    # Damage 1: removing Durham's hidden quadrant proto-flying arches fails vault thrust support check
    no_quadrants = [
        (r, m) for r, m in parts
        if not (r == "carving" and 12.0 <= m.centroid[1] <= 17.5 and 6.2 <= abs(m.centroid[0]) <= 10.2)
    ]
    assert not _durham_structurally_sound(no_quadrants)

    # Damage 2: stripping the 3D incised chevron carvings off the mid-nave drum piers fails check
    no_chevrons = [
        (r, m) for r, m in parts
        if not (r == "carving" and 2.0 <= m.centroid[1] <= 7.2 and abs(m.centroid[2] + 3.0) < 1.3)
    ]
    assert not _durham_structurally_sound(no_chevrons)

    # Damage 3: removing one Norman West Bell Tower fails twin-tower check
    no_west_l = [
        (r, m) for r, m in parts
        if not (m.centroid[1] >= 40.0 and m.centroid[2] < -16.0 and m.centroid[0] < -4.0)
    ]
    assert not _durham_structurally_sound(no_west_l)
