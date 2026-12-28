"""Structural & negative damage tests for Ely Cathedral Great Timber Octagon & Lantern Tower."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_ely_octagon as eo
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("ely_octagon")())


def test_registry_and_watertight_members():
    assert "ely_octagon" in STREAMS
    parts = _collect()
    assert len(parts) >= 5000, f"Expected monumental member count >= 5000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("timber", "oak", "gold", "paint_blue", "lead", "buttress", "glass_gold", "glass_blue", "vault"):
        assert counts[req] >= 25, f"Missing/sparse role {req}: {counts[req]}"


def test_rotated_lantern_posts_and_total_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 54.0, "Octagon Lantern pinnacles & spire should soar above 54 m"
    # Verify all 8 massive 19m vertical oak corner posts of the rotated Lantern at radius R_LAN (5.2 m)
    posts = [
        m.centroid for r, m in parts
        if r == "oak" and 36.0 <= m.centroid[1] <= 41.0 and 4.6 <= np.hypot(m.centroid[0], m.centroid[2]) <= 5.8
    ]
    assert len(posts) == 8, f"Expected 8 vertical oak lantern corner posts, got {len(posts)}"


def _ely_structurally_sound(parts):
    """Verify Hurley's 8 cantilevered timber truss bays, 8 rotated oak lantern posts, and gilded star boss."""
    # 1. All 8 vertical oak lantern corner posts
    posts = [
        m.centroid for r, m in parts
        if r == "oak" and 36.0 <= m.centroid[1] <= 41.0 and 4.6 <= np.hypot(m.centroid[0], m.centroid[2]) <= 5.8
    ]
    if len(posts) != 8:
        return False
    # 2. Cantilevered timber hammer-beam trusses across all 8 quadrants (y in 22..35)
    trusses = [m.centroid for r, m in parts if r == "timber" and 22.0 <= m.centroid[1] <= 35.0]
    if len(trusses) < 48:
        return False
    # 3. Central gilded Christ-in-Majesty star boss crowning the Lantern at y ~ 46.6
    boss = [m for r, m in parts if r == "gold" and 46.0 <= m.centroid[1] <= 47.4 and np.hypot(m.centroid[0], m.centroid[2]) < 0.5]
    if len(boss) < 1:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _ely_structurally_sound(parts)

    # Damage 1: removing Hurley's cantilevered oak hammer-beam trusses fails support check
    no_trusses = [(r, m) for r, m in parts if r != "timber"]
    assert not _ely_structurally_sound(no_trusses)

    # Damage 2: removing one of the 8 vertical oak corner posts fails 8-post check
    no_east_post = [
        (r, m) for r, m in parts
        if not (r == "oak" and 36.0 <= m.centroid[1] <= 41.0 and m.centroid[0] > 4.5 and abs(m.centroid[2]) < 1.0)
    ]
    assert not _ely_structurally_sound(no_east_post)

    # Damage 3: removing the gilded Christ-in-Majesty Lantern boss fails check
    no_boss = [
        (r, m) for r, m in parts
        if not (r == "gold" and 46.0 <= m.centroid[1] <= 47.4 and np.hypot(m.centroid[0], m.centroid[2]) < 0.5)
    ]
    assert not _ely_structurally_sound(no_boss)
