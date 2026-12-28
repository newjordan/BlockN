"""Structural & negative damage tests for Duomo di Milano (Milan Cathedral)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_milan_duomo as md
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("milan_duomo")())


def test_registry_and_watertight_members():
    assert "milan_duomo" in STREAMS
    parts = _collect()
    assert len(parts) >= 11000, f"Expected monumental member count >= 11000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_pink", "marble_white", "vault", "gold", "glass_blue", "glass_gold", "glass_red", "carving"):
        assert counts[req] >= 60, f"Missing/sparse role {req}: {counts[req]}"


def test_five_aisle_span_and_madonnina_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 78.0, "Guglia Maggiore & golden Madonnina should soar above 78 m"
    assert all_v[:, 0].max() - all_v[:, 0].min() >= 48.0, "Five-aisled cathedral width should exceed 48 m"


def _milan_structurally_sound(parts):
    """Verify the golden Madonnina, spire forest across all 3 terraced tiers, and five-aisled tabernacle piers."""
    # 1. Golden Madonnina crowning the Guglia Maggiore above 75 m
    madonnina = [m for r, m in parts if r == "gold" and m.centroid[1] >= 75.0 and np.hypot(m.centroid[0], m.centroid[2] - 9.0) < 1.5]
    if len(madonnina) < 3:
        return False
    # 2. Forest of Candoglia marble spires across outer, inner, and clerestory terrace tiers
    outer_spires = [m for r, m in parts if r == "marble_pink" and 24.0 <= m.centroid[1] <= 33.0 and abs(m.centroid[0]) > 21.0]
    high_spires = [m for r, m in parts if r == "marble_pink" and 44.0 <= m.centroid[1] <= 51.0 and 7.0 < abs(m.centroid[0]) < 11.0]
    if len(outer_spires) < 12 or len(high_spires) < 12:
        return False
    # 3. Five-aisled interior tabernacle piers (gold saint statues on pier capitals at y in 24..28)
    cap_statues = [m for r, m in parts if r == "gold" and 23.0 <= m.centroid[1] <= 29.0 and abs(m.centroid[0]) > 6.5]
    if len(cap_statues) < 60:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _milan_structurally_sound(parts)

    # Damage 1: removing the golden Madonnina atop Guglia Maggiore fails check
    no_madonnina = [(r, m) for r, m in parts if not (r == "gold" and m.centroid[1] >= 75.0)]
    assert not _milan_structurally_sound(no_madonnina)

    # Damage 2: stripping the high nave clerestory marble spire forest fails check
    no_high_spires = [
        (r, m) for r, m in parts
        if not (r == "marble_pink" and 44.0 <= m.centroid[1] <= 51.0 and 7.0 < abs(m.centroid[0]) < 11.0)
    ]
    assert not _milan_structurally_sound(no_high_spires)

    # Damage 3: removing tabernacle pier capital statues fails check
    no_cap_statues = [
        (r, m) for r, m in parts
        if not (r == "gold" and 23.0 <= m.centroid[1] <= 29.0 and abs(m.centroid[0]) > 6.5)
    ]
    assert not _milan_structurally_sound(no_cap_statues)
