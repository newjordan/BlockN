"""Structural & negative damage tests for Beauvais Cathedral 48.5 m High-Gothic Choir."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_beauvais_choir as bc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("beauvais_choir")())


def test_registry_and_watertight_members():
    assert "beauvais_choir" in STREAMS
    parts = _collect()
    assert len(parts) >= 4500, f"Expected monumental member count >= 4500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("limestone", "carving", "vault", "buttress", "slate", "bronze", "glass_blue", "glass_red", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["gold"] >= 10, f"Missing/sparse role gold: {counts['gold']}"


def test_world_record_48_5m_vault_height_ratio():
    parts = _collect()
    vault_y = max(m.vertices[:, 1].max() for r, m in parts if r == "vault")
    assert 48.0 <= vault_y <= 50.0, f"Expected Beauvais world-record ~48.5 m vault crown, got {vault_y:.2f} m"
    # Verify height-to-clear-span ratio exceeds 3.2:1!
    ratio = vault_y / (2.0 * bc.HALF_C)
    assert ratio >= 3.2, f"Expected audacious Beauvais vault ratio >= 3.2:1, got {ratio:.2f}:1"


def _beauvais_structurally_sound(parts):
    """Verify triple-tier double-leap giant flying buttresses, bronze tie-rods, and 7-sided chevet."""
    # 1. Double-leap flying buttresses spanning BOTH inner (7.2..14.4) AND outer (14.4..21.6) leaps at y = 22..47 m
    inner_fly = [
        m for r, m in parts
        if r == "buttress" and 22.0 <= m.centroid[1] <= 47.0 and 8.0 <= abs(m.centroid[0]) <= 13.5 and -15.0 <= m.centroid[2] <= 11.0
    ]
    outer_fly = [
        m for r, m in parts
        if r == "buttress" and 22.0 <= m.centroid[1] <= 47.0 and 15.2 <= abs(m.centroid[0]) <= 20.8 and -15.0 <= m.centroid[2] <= 11.0
    ]
    if len(inner_fly) < 80 or len(outer_fly) < 80:
        return False
    # 2. Structural bronze tie-rods clamping flyers against wind sway
    rods = [m for r, m in parts if r == "bronze" and 25.0 <= m.centroid[1] <= 43.0]
    if len(rods) < 20:
        return False
    # 3. 7-sided apse radiating chevet extending east past z = +18 m
    chevet = [m for r, m in parts if m.centroid[2] > 18.0]
    if len(chevet) < 100:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _beauvais_structurally_sound(parts)

    # Damage 1: removing outer-leap flying buttresses fails double-leap thrust check
    no_outer = [
        (r, m) for r, m in parts
        if not (r == "buttress" and 15.2 <= abs(m.centroid[0]) <= 20.8 and 22.0 <= m.centroid[1] <= 47.0)
    ]
    assert not _beauvais_structurally_sound(no_outer)

    # Damage 2: removing bronze tie-rods fails wind-sway stability check
    no_rods = [(r, m) for r, m in parts if r != "bronze"]
    assert not _beauvais_structurally_sound(no_rods)

    # Damage 3: removing radiating eastern chevet apse fails chevet check
    no_chevet = [(r, m) for r, m in parts if m.centroid[2] <= 18.0]
    assert not _beauvais_structurally_sound(no_chevet)
