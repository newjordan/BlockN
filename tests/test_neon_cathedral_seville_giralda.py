"""Structural & negative damage tests for Seville Cathedral & La Giralda."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_seville_giralda as sg
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("seville_giralda")())


def test_registry_and_watertight_members():
    assert "seville_giralda" in STREAMS
    parts = _collect()
    assert len(parts) >= 4500, f"Expected monumental member count >= 4500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("terracotta", "brick_header", "travertine", "limestone", "vault", "bronze", "gold", "foliage", "glass_blue", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_giralda_104m_height_and_internal_ramp():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 104.0, "La Giralda bronze Giraldillo weathervane should soar above 104 m"
    # Verify internal helical equestrian ramps spiraling inside La Giralda's hollow Almohad shaft!
    ramps = [
        m for r, m in parts
        if r == "terracotta"
        and 2.0 <= m.centroid[1] <= 66.0
        and np.hypot(m.centroid[0] - sg.GX, m.centroid[2] - sg.GZ) <= 4.5
    ]
    assert len(ramps) >= 24, f"Expected >= 24 helical internal equestrian ramp flights inside La Giralda, got {len(ramps)}"


def _seville_structurally_sound(parts):
    """Verify Sebka relief panels, Renaissance bronze bells, 20 m Gilded Retablo Mayor, and Patio de los Naranjos."""
    # 1. Almohad Sebka diamond-lattice relief ribs wrapping all 4 faces of La Giralda (`y = 20..62`)
    sebka = [
        m for r, m in parts
        if r == "brick_header" and 20.0 <= m.centroid[1] <= 62.0 and np.hypot(m.centroid[0] - sg.GX, m.centroid[2] - sg.GZ) >= 5.5
    ]
    if len(sebka) < 150:
        return False
    # 2. Hanging cast-bronze cathedral bells inside the 1568 Renaissance belfry (`y = 70..78`)
    bells = [
        m for r, m in parts
        if r == "bronze" and 70.0 <= m.centroid[1] <= 78.0 and np.hypot(m.centroid[0] - sg.GX, m.centroid[2] - sg.GZ) <= 8.5
    ]
    if len(bells) < 16:
        return False
    # 3. Colossal 20 m Gilded Retablo Mayor inside the 5-aisled Gothic hall (`x in -7..+3, z in 2..4.5, y in 2..24`)
    retablo = [
        m for r, m in parts
        if r == "gold" and -7.0 <= m.centroid[0] <= 3.0 and 2.0 <= m.centroid[2] <= 4.5 and 2.0 <= m.centroid[1] <= 24.0
    ]
    if len(retablo) < 30:
        return False
    # 4. Patio de los Naranjos orange trees (`z > 9.0, x < 12.0`)
    trees = [m for r, m in parts if r == "foliage" and m.centroid[2] > 9.0 and m.centroid[0] < 12.0]
    if len(trees) < 18:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _seville_structurally_sound(parts)

    # Damage 1: stripping the Almohad Sebka diamond-lattice brickwork off La Giralda fails check
    no_sebka = [
        (r, m) for r, m in parts
        if not (r == "brick_header" and 20.0 <= m.centroid[1] <= 62.0 and np.hypot(m.centroid[0] - sg.GX, m.centroid[2] - sg.GZ) >= 5.5)
    ]
    assert not _seville_structurally_sound(no_sebka)

    # Damage 2: removing the hanging bronze bells from the Renaissance belfry fails check
    no_bells = [
        (r, m) for r, m in parts
        if not (r == "bronze" and 70.0 <= m.centroid[1] <= 78.0)
    ]
    assert not _seville_structurally_sound(no_bells)

    # Damage 3: removing the 20 m Gilded Retablo Mayor fails sanctuary check
    no_retablo = [
        (r, m) for r, m in parts
        if not (r == "gold" and -7.0 <= m.centroid[0] <= 3.0 and 2.0 <= m.centroid[2] <= 4.5)
    ]
    assert not _seville_structurally_sound(no_retablo)
