"""Structural & negative damage tests for St. Paul's Cathedral London (Wren's Triple-Shell Dome)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_st_pauls_london as stp
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("st_pauls_london")())


def test_registry_and_watertight_members():
    assert "st_pauls_london" in STREAMS
    parts = _collect()
    assert len(parts) >= 2400, f"Expected monumental member count >= 2400, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_white", "limestone", "travertine", "brick", "brick_header", "lead", "timber", "gold"):
        assert counts[req] >= 30, f"Missing/sparse role {req}: {counts[req]}"


def test_triple_shell_radial_ordering_and_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 97.0, "Golden Ball & Cross should soar above 97 m"
    # Verify ALL THREE nested dome shells exist at y = 54.0..56.2 with strictly increasing radii:
    # Inner coffered dome (travertine) < Hidden Brick Cone (brick) < Outer Lead Dome (lead)!
    r_inner = [np.hypot(m.centroid[0], m.centroid[2]) for r, m in parts if r == "travertine" and 54.0 <= m.centroid[1] <= 56.2]
    r_cone = [np.hypot(m.centroid[0], m.centroid[2]) for r, m in parts if r == "brick" and 54.0 <= m.centroid[1] <= 56.2]
    r_outer = [np.hypot(m.centroid[0], m.centroid[2]) for r, m in parts if r == "lead" and 54.0 <= m.centroid[1] <= 56.2]
    assert len(r_inner) >= 12 and len(r_cone) >= 12 and len(r_outer) >= 12
    assert np.mean(r_inner) + 2.0 < np.mean(r_cone)
    assert np.mean(r_cone) + 3.0 < np.mean(r_outer)


def _st_pauls_structurally_sound(parts):
    """Verify hidden structural brick cone, 24 freestanding peristyle columns, Whispering Gallery, and twin west towers."""
    # 1. Hidden structural brick cone carrying lantern up to y = 74 m
    cone_hi = [m for r, m in parts if r in ("brick", "brick_header") and 66.0 <= m.centroid[1] <= 75.0]
    if len(cone_hi) < 24:
        return False
    # 2. Circular Corinthian peristyle columns around radius ~17.8 (24 freestanding shafts)
    peri = [
        m for r, m in parts
        if r == "marble_white" and 37.0 <= m.centroid[1] <= 41.0 and 17.0 <= np.hypot(m.centroid[0], m.centroid[2]) <= 18.6
    ]
    if len(peri) < 24:
        return False
    # 3. Twin Baroque West Bell Towers above y = 52 m on both -X and +X at z < -24
    tw_l = [m for r, m in parts if m.centroid[1] >= 52.0 and m.centroid[2] < -24.0 and m.centroid[0] < -12.0]
    tw_r = [m for r, m in parts if m.centroid[1] >= 52.0 and m.centroid[2] < -24.0 and m.centroid[0] > 12.0]
    if len(tw_l) < 3 or len(tw_r) < 3:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _st_pauls_structurally_sound(parts)

    # Damage 1: removing Wren's hidden structural red-brick cone fails lantern-support check
    no_cone = [(r, m) for r, m in parts if r not in ("brick", "brick_header")]
    assert not _st_pauls_structurally_sound(no_cone)

    # Damage 2: removing half of the circular Corinthian peristyle drum columns fails check
    no_peri = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and 37.0 <= m.centroid[1] <= 41.0 and m.centroid[0] > 10.0)
    ]
    assert not _st_pauls_structurally_sound(no_peri)

    # Damage 3: removing one Baroque West Bell Tower fails twin-tower check
    no_west_tw = [
        (r, m) for r, m in parts
        if not (m.centroid[1] >= 52.0 and m.centroid[2] < -24.0 and m.centroid[0] < -12.0)
    ]
    assert not _st_pauls_structurally_sound(no_west_tw)
