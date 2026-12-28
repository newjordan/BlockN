"""Structural & negative damage tests for Reims Coronation Cathedral (Notre-Dame de Reims)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_reims_coronation as rc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("reims_coronation")())


def test_registry_and_watertight_members():
    assert "reims_coronation" in STREAMS
    parts = _collect()
    assert len(parts) >= 5500, f"Expected monumental member count >= 5500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("limestone", "carving", "vault", "buttress", "slate", "gold", "glass_blue", "glass_red", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_twin_81m_towers_and_high_gallery_of_kings():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 81.0, "Twin openwork Coronation towers & corner turrets should soar above 81 m"
    # Verify Reims's signature High Gallery of Kings sits ABOVE the Great West Rose Window (`y = 43.2..50.8` > `Y_ROSE_C = 32.5`)!
    kings = [
        m for r, m in parts
        if r == "gold" and rc.Y_KINGS0 <= m.centroid[1] <= rc.Y_KINGS1 and m.centroid[2] < -20.5
    ]
    assert len(kings) >= 15, f"Expected >= 15 gilded Coronation Kings in elevated Gallery of Kings, got {len(kings)}"


def _reims_structurally_sound(parts):
    """Verify Reims's triple glazed portal-rose tympana, high Gallery of Kings, and gilded Angel-Tabernacle flyers."""
    # 1. Triple Glazed Portal-Rose Tympana (`y = 9.0..15.5, z in -20.6..-19.4`)
    portal_glass = [
        m for r, m in parts
        if r.startswith("glass_") and 9.0 <= m.centroid[1] <= 15.5 and -20.6 <= m.centroid[2] <= -19.4
    ]
    if len(portal_glass) < 40:
        return False
    # 2. High Gallery of Kings above the Great Rose Window (`y = 43.2..50.8`)
    kings = [
        m for r, m in parts
        if r == "gold" and rc.Y_KINGS0 <= m.centroid[1] <= rc.Y_KINGS1 and m.centroid[2] < -20.5
    ]
    if len(kings) < 15:
        return False
    # 3. Gilded Angels inside the outer Flying-Buttress Tabernacles (`|x| > 14.0, y = 25..29.5`)
    angels = [
        m for r, m in parts
        if r == "gold" and abs(m.centroid[0]) >= 14.5 and 24.5 <= m.centroid[1] <= 29.5
    ]
    if len(angels) < 6:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _reims_structurally_sound(parts)

    # Damage 1: blocking/removing the glazed stained-glass Portal-Rose Tympana fails Reims check
    no_portal_roses = [
        (r, m) for r, m in parts
        if not (r.startswith("glass_") and 9.0 <= m.centroid[1] <= 15.5 and -20.6 <= m.centroid[2] <= -19.4)
    ]
    assert not _reims_structurally_sound(no_portal_roses)

    # Damage 2: removing the elevated Gallery of Kings above the Great West Rose fails check
    no_kings = [
        (r, m) for r, m in parts
        if not (r == "gold" and rc.Y_KINGS0 <= m.centroid[1] <= rc.Y_KINGS1 and m.centroid[2] < -20.5)
    ]
    assert not _reims_structurally_sound(no_kings)

    # Damage 3: stripping the gilded Reims Angels from the flying-buttress tabernacles fails check
    no_angels = [
        (r, m) for r, m in parts
        if not (r == "gold" and abs(m.centroid[0]) >= 14.5 and 24.5 <= m.centroid[1] <= 29.5)
    ]
    assert not _reims_structurally_sound(no_angels)
