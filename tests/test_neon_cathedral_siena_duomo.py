"""Structural & negative damage tests for Siena Cathedral (Duomo di Siena)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_siena_duomo as sd
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("siena_duomo")())


def test_registry_and_watertight_members():
    assert "siena_duomo" in STREAMS
    parts = _collect()
    assert len(parts) >= 5500, f"Expected monumental member count >= 5500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_white", "floor_dark", "gold", "paint_blue", "lead", "terracotta", "marble_pink", "glass_blue"):
        assert counts[req] >= 40, f"Missing/sparse role {req}: {counts[req]}"


def test_campanile_and_hexagonal_dome_heights():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 65.0, "Zebra-striped Campanile spire should soar above 65 m"
    # Verify alternating black-and-white zebra striping on Campanile shaft
    dark_camp = [
        m for r, m in parts
        if r == "floor_dark" and 18.0 <= m.centroid[1] <= 54.0 and np.hypot(m.centroid[0] - sd.CAMP_X, m.centroid[2] - sd.CAMP_Z) < 5.0
    ]
    white_camp = [
        m for r, m in parts
        if r == "marble_white" and 18.0 <= m.centroid[1] <= 54.0 and np.hypot(m.centroid[0] - sd.CAMP_X, m.centroid[2] - sd.CAMP_Z) < 5.0
    ]
    assert len(dark_camp) >= 120 and len(white_camp) >= 240


def _siena_structurally_sound(parts):
    """Verify hexagonal dome lantern, zebra-striped Campanile, and triple golden mosaic West Facade gables."""
    # 1. Hexagonal dome lantern & orb centered at (0, CROSS_Z) above y = 49 m
    dome_orb = [
        m for r, m in parts
        if r == "gold" and m.centroid[1] >= 51.0 and np.hypot(m.centroid[0], m.centroid[2] - sd.CROSS_Z) < 1.5
    ]
    if len(dome_orb) < 2:
        return False
    # 2. Zebra-striped Campanile spire above 60 m at (CAMP_X, CAMP_Z)
    camp_top = [
        m for r, m in parts
        if m.centroid[1] >= 60.0 and np.hypot(m.centroid[0] - sd.CAMP_X, m.centroid[2] - sd.CAMP_Z) < 2.0
    ]
    if len(camp_top) < 1:
        return False
    # 3. Three golden mosaic gable finials along West Facade (x = -9.4, 0, +9.4; z near -18.9)
    finials = [
        m.centroid[0] for r, m in parts
        if r == "gold" and m.centroid[1] >= 26.5 and m.centroid[2] <= sd.BAY_ZS[0] - 0.4
    ]
    if not (any(x < -6.0 for x in finials) and any(abs(x) < 2.0 for x in finials) and any(x > 6.0 for x in finials)):
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _siena_structurally_sound(parts)

    # Damage 1: knocking off the Campanile spire fails check
    no_camp_spire = [
        (r, m) for r, m in parts
        if not (m.centroid[1] >= 60.0 and np.hypot(m.centroid[0] - sd.CAMP_X, m.centroid[2] - sd.CAMP_Z) < 2.0)
    ]
    assert not _siena_structurally_sound(no_camp_spire)

    # Damage 2: removing the Hexagonal Dome gilded orb & cross fails check
    no_dome_orb = [
        (r, m) for r, m in parts
        if not (r == "gold" and m.centroid[1] >= 51.0 and np.hypot(m.centroid[0], m.centroid[2] - sd.CROSS_Z) < 1.5)
    ]
    assert not _siena_structurally_sound(no_dome_orb)

    # Damage 3: removing the central West Facade golden mosaic gable fails check
    no_center_gable = [
        (r, m) for r, m in parts
        if not (r == "gold" and m.centroid[1] >= 26.5 and abs(m.centroid[0]) < 2.0 and m.centroid[2] <= sd.BAY_ZS[0] - 0.4)
    ]
    assert not _siena_structurally_sound(no_center_gable)
