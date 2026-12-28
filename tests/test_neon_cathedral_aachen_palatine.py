"""Structural & negative damage tests for Palatine Chapel of Charlemagne at Aachen."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_aachen_palatine as ap
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("aachen_palatine")())


def test_registry_and_watertight_members():
    assert "aachen_palatine" in STREAMS
    parts = _collect()
    assert len(parts) >= 2500, f"Expected monumental member count >= 2500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("limestone", "marble_white", "marble_pink", "marble_green", "bronze", "gold", "copper", "glass_blue", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_octagon_cupola_and_westwerk_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 54.0, "Westwerk spire & cross should soar above 54 m"
    # Verify golden mosaic octagonal cupola spans y = 24.4..32.0 over the central octagon
    gold_dome = [
        m for r, m in parts
        if r == "gold" and 24.5 <= m.centroid[1] <= 32.5 and np.hypot(m.centroid[0], m.centroid[2]) < 8.0
    ]
    assert len(gold_dome) >= 30, f"Expected golden mosaic octagonal cloister vault, got {len(gold_dome)}"


def _aachen_structurally_sound(parts):
    """Verify double-tier Ravenna spolia columns, cast-bronze Carolingian railings, and Charlemagne's Marble Throne."""
    # 1. Double-tiered spolia marble columns inside all 8 upper gallery arches (`y = 11..18`)
    spolia = [
        m for r, m in parts
        if r in ("marble_green", "marble_pink", "marble_white")
        and 11.5 <= m.centroid[1] <= 17.5
        and 5.8 <= np.hypot(m.centroid[0], m.centroid[2]) <= 7.6
    ]
    if len(spolia) < 28:
        return False
    # 2. Cast-bronze Carolingian gallery railings (`Bronzegitter`, `y = 10.7..12.3`)
    bronze_rail = [
        m for r, m in parts
        if r == "bronze" and 10.6 <= m.centroid[1] <= 12.4 and 5.5 <= np.hypot(m.centroid[0], m.centroid[2]) <= 7.5
    ]
    if len(bronze_rail) < 60:
        return False
    # 3. Charlemagne's white marble Imperial Throne on the West Gallery (`z = -11.5..-8.0, y = 10.6..14.5`)
    throne = [
        m for r, m in parts
        if r == "marble_white" and -11.5 <= m.centroid[2] <= -8.0 and 10.6 <= m.centroid[1] <= 14.5 and abs(m.centroid[0]) <= 2.0
    ]
    if len(throne) < 8:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _aachen_structurally_sound(parts)

    # Damage 1: stripping the antique Roman/Ravenna spolia marble columns fails gallery screen check
    no_spolia = [
        (r, m) for r, m in parts
        if not (r in ("marble_green", "marble_pink", "marble_white") and 11.5 <= m.centroid[1] <= 17.5 and 5.8 <= np.hypot(m.centroid[0], m.centroid[2]) <= 7.6)
    ]
    assert not _aachen_structurally_sound(no_spolia)

    # Damage 2: removing Charlemagne's cast-bronze Carolingian gallery railings fails check
    no_rail = [
        (r, m) for r, m in parts
        if not (r == "bronze" and 10.6 <= m.centroid[1] <= 12.4)
    ]
    assert not _aachen_structurally_sound(no_rail)

    # Damage 3: removing Charlemagne's Marble Imperial Throne fails check
    no_throne = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and -11.5 <= m.centroid[2] <= -8.0 and 10.6 <= m.centroid[1] <= 14.5)
    ]
    assert not _aachen_structurally_sound(no_throne)
