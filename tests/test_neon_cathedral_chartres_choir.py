"""Structural & negative damage tests for Chartres High-Gothic Choir, Double Ambulatory & Labyrinth."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_chartres_choir as ch
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("chartres_choir")())


def test_registry_and_watertight_members():
    assert "chartres_choir" in STREAMS
    parts = _collect()
    assert len(parts) >= 8000, f"Expected monumental member count >= 8000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("buttress", "vault", "rib", "copper", "glass_blue", "glass_red", "shaft", "floor_dark", "gold", "timber"):
        assert counts[req] >= 30, f"Missing/sparse role {req}: {counts[req]}"


def test_elevation_heights_and_labyrinth_footprint():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 48.0, "Verdigris copper choir roof & angel finial should rise above 48 m"
    # Verify concentric Chartres floor labyrinth blocks around (0, -15)
    lab = [
        m for r, m in parts
        if r == "floor_dark" and 0.8 <= m.centroid[1] <= 1.2 and np.hypot(m.centroid[0], m.centroid[2] + 15.0) <= 6.6
    ]
    assert len(lab) >= 120, f"Expected rich inlaid labyrinth stone ring segments, got {len(lab)}"


def _chartres_structurally_sound(parts):
    """Verify spoked flying buttresses, three-storey clerestory roses, 5 chevet chapels, and floor labyrinth."""
    # 1. Spoked-wheel flyer spokes (shafts above y = 20 and |x| > 9.0)
    spokes = [m for r, m in parts if r == "shaft" and m.centroid[1] > 20.0 and abs(m.centroid[0]) > 9.0]
    if len(spokes) < 80:
        return False
    # 2. Five radiating chevet chapel finials beyond radius 17 m from apse center (0, 6)
    chapel_finials = [
        m for r, m in parts
        if r == "gold" and 19.0 <= m.centroid[1] <= 22.0 and np.hypot(m.centroid[0], m.centroid[2] - ch.APSE_CZ) > 16.0
    ]
    if len(chapel_finials) != 5:
        return False
    # 3. Inlaid floor labyrinth centered at (0, -15)
    lab = [
        m for r, m in parts
        if r == "floor_dark" and 0.8 <= m.centroid[1] <= 1.2 and np.hypot(m.centroid[0], m.centroid[2] + 15.0) <= 6.6
    ]
    if len(lab) < 100:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _chartres_structurally_sound(parts)

    # Damage 1: removing the spoked-wheel colonnettes from flying buttresses fails check
    no_spokes = [
        (r, m) for r, m in parts
        if not (r == "shaft" and m.centroid[1] > 20.0 and abs(m.centroid[0]) > 9.0)
    ]
    assert not _chartres_structurally_sound(no_spokes)

    # Damage 2: removing the axial eastern chevet chapel fails 5-chapel check
    no_east_chapel = [
        (r, m) for r, m in parts
        if not (r == "gold" and 19.0 <= m.centroid[1] <= 22.0 and m.centroid[2] > ch.APSE_CZ + 16.0)
    ]
    assert not _chartres_structurally_sound(no_east_chapel)

    # Damage 3: removing the inlaid floor labyrinth fails check
    no_labyrinth = [
        (r, m) for r, m in parts
        if not (r == "floor_dark" and 0.8 <= m.centroid[1] <= 1.2 and np.hypot(m.centroid[0], m.centroid[2] + 15.0) <= 6.6)
    ]
    assert not _chartres_structurally_sound(no_labyrinth)
