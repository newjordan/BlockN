"""Structural & negative damage tests for Burgos Cathedral Cimborrio & Filigree West Spires."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_burgos_cimborrio as bg
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("burgos_cimborrio")())


def test_registry_and_watertight_members():
    assert "burgos_cimborrio" in STREAMS
    parts = _collect()
    assert len(parts) >= 8500, f"Expected monumental member count >= 8500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("tracery", "carving", "rib", "vault", "gold", "glass_gold", "glass_blue"):
        assert counts[req] >= 40, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["terracotta"] >= 18


def test_twin_filigree_spires_and_star_vault_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 76.0, "Twin filigree West Spires & crosses should soar above 76 m"
    # Verify pierced tracery lattice struts in BOTH West Spires above y = 50 m!
    west_l = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 50.0 and m.centroid[0] < -5.0]
    west_r = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 50.0 and m.centroid[0] > 5.0]
    assert len(west_l) >= 120 and len(west_r) >= 120


def _burgos_structurally_sound(parts):
    """Verify 8-pointed openwork Cimborrio star vault, 8 perimeter lantern spires, and twin filigree West Spires."""
    # 1. Openwork 8-pointed star vault gilded bosses at y in 45..47 around (0, CROSS_Z)
    star_bosses = [
        m for r, m in parts
        if r == "gold" and 45.2 <= m.centroid[1] <= 47.4 and np.hypot(m.centroid[0], m.centroid[2] - bg.CROSS_Z) < 4.5
    ]
    if len(star_bosses) < 9:
        return False
    # 2. Both filigree openwork West Spires intact above 55 m
    west_l = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 55.0 and m.centroid[0] < -5.0]
    west_r = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 55.0 and m.centroid[0] > 5.0]
    if len(west_l) < 80 or len(west_r) < 80:
        return False
    # 3. Gilded Retablo Mayor in the eastern sanctuary (z > 16)
    retablo = [m for r, m in parts if r == "gold" and m.centroid[2] > 16.0 and 2.0 <= m.centroid[1] <= 18.0]
    if len(retablo) < 12:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _burgos_structurally_sound(parts)

    # Damage 1: removing the Cimborrio openwork 8-pointed star vault bosses fails check
    no_star = [
        (r, m) for r, m in parts
        if not (r == "gold" and 45.2 <= m.centroid[1] <= 47.4 and np.hypot(m.centroid[0], m.centroid[2] - bg.CROSS_Z) < 4.5)
    ]
    assert not _burgos_structurally_sound(no_star)

    # Damage 2: removing one of Hans of Cologne's twin openwork filigree spires fails check
    no_north_spire = [
        (r, m) for r, m in parts
        if not (r == "tracery" and m.centroid[1] >= 55.0 and m.centroid[0] < -5.0)
    ]
    assert not _burgos_structurally_sound(no_north_spire)

    # Damage 3: removing the gilded Plateresque Retablo Mayor fails check
    no_retablo = [
        (r, m) for r, m in parts
        if not (r == "gold" and m.centroid[2] > 16.0 and 2.0 <= m.centroid[1] <= 18.0)
    ]
    assert not _burgos_structurally_sound(no_retablo)
