"""Structural & negative damage tests for Cologne Cathedral (Kölner Dom)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_cologne_west as cw
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("cologne_west")())


def test_registry_and_watertight_members():
    assert "cologne_west" in STREAMS
    parts = _collect()
    assert len(parts) >= 11000, f"Expected monumental member count >= 11000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("tracery", "carving", "buttress", "vault", "rib", "glass_blue", "glass_red", "slate"):
        assert counts[req] >= 40, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["gold"] >= 7


def test_twin_123m_openwork_spires_and_kreuzblumen():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 122.0, "Twin Cologne openwork spires & Kreuzblume finials should soar above 122 m"
    # Verify BOTH North (-X) and South (+X) openwork spires have dense tracery lattice above y = 90 m!
    sp_n = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 90.0 and m.centroid[0] < -8.0]
    sp_s = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 90.0 and m.centroid[0] > 8.0]
    assert len(sp_n) >= 180 and len(sp_s) >= 180


def _cologne_structurally_sound(parts):
    """Verify twin openwork stone-lace spires, twin giant Kreuzblumen, and double-leap nave flying buttresses."""
    # 1. Both openwork spires intact above 90 m
    sp_n = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 90.0 and m.centroid[0] < -8.0]
    sp_s = [m for r, m in parts if r == "tracery" and m.centroid[1] >= 90.0 and m.centroid[0] > 8.0]
    if len(sp_n) < 180 or len(sp_s) < 180:
        return False
    # 2. Both giant Kreuzblume gilded finial tips above 121 m
    kb_n = [m for r, m in parts if r == "gold" and m.centroid[1] >= 121.0 and m.centroid[0] < -8.0]
    kb_s = [m for r, m in parts if r == "gold" and m.centroid[1] >= 121.0 and m.centroid[0] > 8.0]
    if len(kb_n) < 1 or len(kb_s) < 1:
        return False
    # 3. Double-leap flying buttresses on nave (z >= -6, y in 24..37, |x| in 8..19)
    flyers = [m for r, m in parts if r == "buttress" and m.centroid[2] >= -6.2 and 24.0 <= m.centroid[1] <= 38.0 and 8.0 < abs(m.centroid[0]) < 19.0]
    if len(flyers) < 150:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _cologne_structurally_sound(parts)

    # Damage 1: removing the North openwork spire lattice fails twin-spire check
    no_north_spire = [
        (r, m) for r, m in parts
        if not (r == "tracery" and m.centroid[1] >= 90.0 and m.centroid[0] < -8.0)
    ]
    assert not _cologne_structurally_sound(no_north_spire)

    # Damage 2: knocking off the South Kreuzblume finial fails check
    no_south_kb = [
        (r, m) for r, m in parts
        if not (r == "gold" and m.centroid[1] >= 121.0 and m.centroid[0] > 8.0)
    ]
    assert not _cologne_structurally_sound(no_south_kb)

    # Damage 3: removing the nave double-leap flying buttresses fails check
    no_flyers = [
        (r, m) for r, m in parts
        if not (r == "buttress" and m.centroid[2] >= -6.2 and 24.0 <= m.centroid[1] <= 38.0 and 8.0 < abs(m.centroid[0]) < 19.0)
    ]
    assert not _cologne_structurally_sound(no_flyers)
