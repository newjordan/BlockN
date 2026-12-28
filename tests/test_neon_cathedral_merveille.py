"""Structural & negative damage tests for Mont-Saint-Michel La Merveille Three-Tier Cliff Abbey."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_merveille as mv
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("merveille")())


def test_registry_and_watertight_members():
    assert "merveille" in STREAMS
    parts = _collect()
    assert len(parts) >= 5000, f"Expected monumental member count >= 5000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("cliff", "granite", "buttress", "vault", "rib", "marble_pink", "foliage", "oak", "slate", "water"):
        assert counts[req] >= 12 or req == "water", f"Missing/sparse role {req}: {counts[req]}"
    assert counts["water"] >= 2


def test_three_stacked_tiers_and_cliff_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 39.0, "Refectory ridge & gable cross should rise above 39 m"
    # Verify three distinct vertical vaulting/roofing tiers exist
    t1_vaults = [m for r, m in parts if r == "vault" and 8.4 <= m.centroid[1] <= 12.2]
    t2_vaults = [m for r, m in parts if r == "vault" and 17.6 <= m.centroid[1] <= 21.8]
    t3_cloister = [m for r, m in parts if r == "marble_pink" and 23.0 <= m.centroid[1] <= 26.5]
    assert len(t1_vaults) >= 200 and len(t2_vaults) >= 400 and len(t3_cloister) >= 35


def _abbey_structurally_sound(parts):
    """Verify triple-colonnade Knights' Hall piers, 11 north cliff buttresses, and elevated Cloister quinconce."""
    # 1. Triple colonnade in Salle des Chevaliers (x < 0, y in 13..17, 3 distinct Z rows)
    knight_cols = [
        m.centroid for r, m in parts
        if r == "granite" and -25.0 < m.centroid[0] < -2.0 and 14.0 < m.centroid[1] < 16.5 and len(m.vertices) >= 16
    ]
    z_rows = sorted({round(c[2], 1) for c in knight_cols})
    if len(z_rows) < 3 or len(knight_cols) < 12:
        return False
    # 2. All 11 north cliff buttresses at z < -8.8
    buttress_xs = {
        round(m.centroid[0], 1)
        for r, m in parts
        if r == "buttress" and m.centroid[2] < -9.0 and 14.0 < m.centroid[1] < 20.0
    }
    if len(buttress_xs) < 11:
        return False
    # 3. Elevated Cloister double colonnade above y = 22.5
    cloister_shafts = [m for r, m in parts if r == "marble_pink" and m.centroid[1] > 23.0]
    if len(cloister_shafts) < 30:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _abbey_structurally_sound(parts)

    # Damage 1: removing one row of Knights' Hall triple colonnade fails check
    no_row = [
        (r, m) for r, m in parts
        if not (r == "granite" and -25.0 < m.centroid[0] < -2.0 and 14.0 < m.centroid[1] < 16.5 and abs(m.centroid[2] - 0.2) < 0.8)
    ]
    assert not _abbey_structurally_sound(no_row)

    # Damage 2: removing north cliff buttresses on the east side fails check
    no_east_buttresses = [
        (r, m) for r, m in parts
        if not (r == "buttress" and m.centroid[0] > 10.0 and m.centroid[2] < -9.0)
    ]
    assert not _abbey_structurally_sound(no_east_buttresses)

    # Damage 3: removing the elevated cloister colonnade fails check
    no_cloister = [(r, m) for r, m in parts if not (r == "marble_pink" and m.centroid[1] > 23.0)]
    assert not _abbey_structurally_sound(no_cloister)
