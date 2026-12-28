"""Structural & negative damage tests for Strasbourg Cathedral Rose-Sandstone Spire."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_strasbourg_spire as ss
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("strasbourg_spire")())


def test_registry_and_watertight_members():
    assert "strasbourg_spire" in STREAMS
    parts = _collect()
    assert len(parts) >= 4500, f"Expected monumental member count >= 4500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_pink", "brick_header", "travertine", "vault", "copper", "glass_blue", "glass_red", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["gold"] >= 6, f"Missing/sparse role gold: {counts['gold']}"


def test_asymmetry_and_143m_spire_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 142.0, "North Spire gilt cross should soar to ~143 m"
    # Verify dramatic Strasbourg asymmetry: North Tower (x < -4) rises to 143 m while South Tower (x > +4) stops at ~70 m!
    north_max = max(m.vertices[:, 1].max() for _, m in parts if m.centroid[0] < -4.0 and m.centroid[2] < -10.0)
    south_max = max(m.vertices[:, 1].max() for _, m in parts if m.centroid[0] > 4.0 and m.centroid[2] < -10.0)
    assert north_max >= 142.0 and south_max <= 74.0, f"Expected asymmetrical towers (north={north_max:.1f}, south={south_max:.1f})"


def _strasbourg_structurally_sound(parts):
    """Verify freestanding harp-string screen, 4 spiral-staircase turrets on the Octagon, and stepped openwork pyramid spire."""
    # 1. Freestanding Harp-String Tracery Screen standing proud at z < -21.6 (in front of Z_FAC = -20.8)
    harp = [
        m for r, m in parts
        if r == "travertine" and m.centroid[2] < -21.6 and 22.0 <= m.centroid[1] <= 62.0
    ]
    if len(harp) < 25:
        return False
    # 2. Four diagonal freestanding spiral-staircase turrets flanking the North Octagon (y = 66..95)
    helical = [
        m for r, m in parts
        if r == "brick_header" and 66.0 <= m.centroid[1] <= 95.0 and np.hypot(m.centroid[0] + ss.TX, m.centroid[2] - ss.Z_TOWER) >= 4.9
    ]
    if len(helical) < 80:
        return False
    # 3. Stepped openwork pyramid spire tiers above y = 98 m
    spire_tiers = [
        m for r, m in parts
        if 98.0 <= m.centroid[1] <= 136.0 and np.hypot(m.centroid[0] + ss.TX, m.centroid[2] - ss.Z_TOWER) <= 5.5
    ]
    if len(spire_tiers) < 120:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _strasbourg_structurally_sound(parts)

    # Damage 1: stripping Erwin von Steinbach's freestanding harp-string tracery screen fails check
    no_harp = [
        (r, m) for r, m in parts
        if not (r == "travertine" and m.centroid[2] < -21.6 and 22.0 <= m.centroid[1] <= 62.0)
    ]
    assert not _strasbourg_structurally_sound(no_harp)

    # Damage 2: removing the 4 freestanding helical spiral-staircase turrets fails check
    no_turrets = [
        (r, m) for r, m in parts
        if not (r == "brick_header" and 66.0 <= m.centroid[1] <= 95.0 and np.hypot(m.centroid[0] + ss.TX, m.centroid[2] - ss.Z_TOWER) >= 4.9)
    ]
    assert not _strasbourg_structurally_sound(no_turrets)

    # Damage 3: decapitating Johannes Hultz's stepped openwork pyramid spire fails check
    no_spire = [
        (r, m) for r, m in parts
        if not (98.0 <= m.centroid[1] <= 136.0)
    ]
    assert not _strasbourg_structurally_sound(no_spire)
