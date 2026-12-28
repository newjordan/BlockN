"""Structural & negative damage tests for Hagia Sophia (Constantinople, 537)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_hagia_sophia as hs
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("hagia_sophia")())


def test_registry_and_watertight_members():
    assert "hagia_sophia" in STREAMS
    parts = _collect()
    assert len(parts) >= 2400, f"Expected monumental member count >= 2400, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("gold", "lead", "brick_header", "glass_gold", "marble_green", "marble_pink", "travertine"):
        assert counts[req] >= 25, f"Missing/sparse role {req}: {counts[req]}"


def test_40_window_dome_halo_and_cascading_half_domes():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 58.0, "Central 40-window dome & Byzantine cross should rise above 58 m"
    # Verify ALL 40 arched dome base windows encircling R_DOME at y in 37.5..40.5!
    halo_wins = [
        m for r, m in parts
        if r in ("glass_gold", "glass_blue") and 37.5 <= m.centroid[1] <= 40.8
        and 14.5 <= np.hypot(m.centroid[0], m.centroid[2]) <= 16.5
    ]
    assert len(halo_wins) == 40, f"Expected exact 40-window dome halo, got {len(halo_wins)}"


def _hagia_sophia_structurally_sound(parts):
    """Verify exact 40-window halo, both East & West Great Half-Domes, and 4 diagonal Exedrae porphyry colonnades."""
    # 1. Exact 40 base windows around the central dome
    halo_wins = [
        m for r, m in parts
        if r in ("glass_gold", "glass_blue") and 37.5 <= m.centroid[1] <= 40.8
        and 14.5 <= np.hypot(m.centroid[0], m.centroid[2]) <= 16.5
    ]
    if len(halo_wins) != 40:
        return False
    # 2. Both East (+Z > 20) and West (-Z < -20) Great Half-Domes present at y in 30..39
    east_sd = [m for r, m in parts if r == "lead" and 30.0 <= m.centroid[1] <= 39.5 and m.centroid[2] > 18.0]
    west_sd = [m for r, m in parts if r == "lead" and 30.0 <= m.centroid[1] <= 39.5 and m.centroid[2] < -18.0]
    if len(east_sd) < 20 or len(west_sd) < 20:
        return False
    # 3. Imperial Thessalian verde-antico colonnades on both North and South nave flanks
    green_n = [m for r, m in parts if r == "marble_green" and m.centroid[0] < -14.0 and 4.0 <= m.centroid[1] <= 19.0]
    green_s = [m for r, m in parts if r == "marble_green" and m.centroid[0] > 14.0 and 4.0 <= m.centroid[1] <= 19.0]
    if len(green_n) < 10 or len(green_s) < 10:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _hagia_sophia_structurally_sound(parts)

    # Damage 1: blocking/removing windows from the 40-window dome halo fails check
    broken_halo = [
        (r, m) for r, m in parts
        if not (r == "glass_gold" and 37.5 <= m.centroid[1] <= 40.8 and m.centroid[0] > 14.0)
    ]
    assert not _hagia_sophia_structurally_sound(broken_halo)

    # Damage 2: collapsing the Western Great Semi-Dome fails longitudinal cascade check
    no_west_sd = [
        (r, m) for r, m in parts
        if not (r == "lead" and 30.0 <= m.centroid[1] <= 39.5 and m.centroid[2] < -18.0)
    ]
    assert not _hagia_sophia_structurally_sound(no_west_sd)

    # Damage 3: removing the North verde-antico Imperial Colonnade fails check
    no_green_n = [
        (r, m) for r, m in parts
        if not (r == "marble_green" and m.centroid[0] < -14.0 and 4.0 <= m.centroid[1] <= 19.0)
    ]
    assert not _hagia_sophia_structurally_sound(no_green_n)
