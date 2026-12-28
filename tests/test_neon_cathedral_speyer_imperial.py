"""Structural & negative damage tests for Speyer Imperial Cathedral (Kaiserdom)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_speyer_imperial as sp
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("speyer_imperial")())


def test_registry_and_watertight_members():
    assert "speyer_imperial" in STREAMS
    parts = _collect()
    assert len(parts) >= 2500, f"Expected monumental member count >= 2500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_pink", "brick_header", "travertine", "vault", "copper", "glass_gold", "gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_four_towers_and_double_cupolas():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 71.0, "Twin East Choir towers & copper spires should soar above 71 m"
    # Verify all FOUR corners have soaring bell towers above y = 55 m!
    for sx in (-1.0, 1.0):
        west_t = [m for r, m in parts if m.centroid[1] >= 55.0 and m.centroid[2] < -16.0 and m.centroid[0] * sx > 5.0]
        east_t = [m for r, m in parts if m.centroid[1] >= 55.0 and m.centroid[2] > 20.0 and m.centroid[0] * sx > 5.0]
        assert len(west_t) >= 2 and len(east_t) >= 2, f"Missing Rhenish tower in quadrant sx={sx}"


def _speyer_structurally_sound(parts):
    """Verify Imperial Crypt columns & sarcophagi, continuous Dwarf-Arcade Gallery, and East+West octagonal cupolas."""
    # 1. Subterranean Salian Imperial Crypt columns supporting the raised East Choir (`y < 5.8`, `z > 12`)
    crypt_cols = [
        m for r, m in parts
        if r == "marble_pink" and 1.0 <= m.centroid[1] <= 5.5 and m.centroid[2] >= 12.5
    ]
    if len(crypt_cols) < 16:
        return False
    # 2. Continuous Rhenish Dwarf-Arcade Gallery (`Zwerggalerie`) miniature travertine colonnettes around eaves (`y = 28..33`)
    dwarf = [
        m for r, m in parts
        if r == "travertine" and 28.0 <= m.centroid[1] <= 33.0
    ]
    if len(dwarf) < 60:
        return False
    # 3. Both East & West Octagonal Crossing Cupolas (`y = 38..52`, `|x| < 5.5`)
    east_cup = [m for r, m in parts if r == "copper" and m.centroid[1] >= 42.0 and m.centroid[2] > 12.0 and abs(m.centroid[0]) < 5.0]
    west_cup = [m for r, m in parts if r == "copper" and m.centroid[1] >= 40.0 and m.centroid[2] < -16.0 and abs(m.centroid[0]) < 5.0]
    if len(east_cup) < 1 or len(west_cup) < 1:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _speyer_structurally_sound(parts)

    # Damage 1: removing subterranean Imperial Crypt columns fails raised-choir support check
    no_crypt = [
        (r, m) for r, m in parts
        if not (r == "marble_pink" and 1.0 <= m.centroid[1] <= 5.5 and m.centroid[2] >= 12.5)
    ]
    assert not _speyer_structurally_sound(no_crypt)

    # Damage 2: stripping the Rhenish Dwarf-Arcade Gallery colonnettes fails check
    no_dwarf = [
        (r, m) for r, m in parts
        if not (r == "travertine" and 28.0 <= m.centroid[1] <= 33.0)
    ]
    assert not _speyer_structurally_sound(no_dwarf)

    # Damage 3: removing the East Crossing Cupola fails double-cupola check
    no_east_cup = [
        (r, m) for r, m in parts
        if not (r == "copper" and m.centroid[1] >= 42.0 and m.centroid[2] > 12.0 and abs(m.centroid[0]) < 5.0)
    ]
    assert not _speyer_structurally_sound(no_east_cup)
