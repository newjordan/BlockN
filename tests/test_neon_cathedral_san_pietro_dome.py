"""Structural & negative damage tests for St. Peter's Double-Shell Ribbed Basilica Dome & Colonnade."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_san_pietro_dome as sp
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("san_pietro_dome")())


def test_registry_and_watertight_members():
    assert "san_pietro_dome" in STREAMS
    parts = _collect()
    assert len(parts) >= 3200, f"Expected monumental member count >= 3200, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "marble_white", "lead", "bronze", "gold", "carving", "glass_gold"):
        assert counts[req] >= 25, f"Missing/sparse role {req}: {counts[req]}"


def test_dome_double_shell_and_total_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 95.0, "Lantern & papal cross should soar above 95 m"
    # Verify double-shell radial cavity between inner coffered shell (travertine) and outer lead shell
    in_r = [
        np.hypot(m.centroid[0], m.centroid[2])
        for r, m in parts
        if r == "travertine" and 58.0 <= m.centroid[1] <= 66.0 and np.hypot(m.centroid[0], m.centroid[2]) > 7.0
    ]
    out_r = [
        np.hypot(m.centroid[0], m.centroid[2])
        for r, m in parts
        if r == "lead" and 58.0 <= m.centroid[1] <= 66.0
    ]
    assert len(in_r) >= 32 and len(out_r) >= 32
    assert np.mean(out_r) - np.mean(in_r) >= 0.85


def _basilica_structurally_sound(parts):
    """Verify 32 paired drum columns, Bernini's 4 helical bronze columns, and twin curved colonnade arms."""
    # 1. 32 paired Corinthian drum columns around radius ~18.7 at y in 36..48
    drum_cols = [
        m for r, m in parts
        if r == "marble_white" and 39.0 <= m.centroid[1] <= 44.0 and 17.5 <= np.hypot(m.centroid[0], m.centroid[2]) <= 20.0
    ]
    if len(drum_cols) < 32:
        return False
    # 2. Bernini's bronze Baldachin beneath the dome (|x|,|z| < 5, y in 4..20)
    baldachin_bronze = [
        m for r, m in parts
        if r == "bronze" and 4.0 <= m.centroid[1] <= 20.0 and np.hypot(m.centroid[0], m.centroid[2]) < 6.0
    ]
    if len(baldachin_bronze) < 80:
        return False
    # 3. Sweeping curved Tuscan colonnade on BOTH +X and -X sides of Piazza San Pietro (z < -45)
    col_e = [m for r, m in parts if r == "marble_white" and m.centroid[2] < -45.0 and m.centroid[0] > 20.0]
    col_w = [m for r, m in parts if r == "marble_white" and m.centroid[2] < -45.0 and m.centroid[0] < -20.0]
    if len(col_e) < 35 or len(col_w) < 35:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _basilica_structurally_sound(parts)

    # Damage 1: removing Bernini's bronze Baldachin fails check
    no_baldachin = [
        (r, m) for r, m in parts
        if not (r == "bronze" and 4.0 <= m.centroid[1] <= 20.0 and np.hypot(m.centroid[0], m.centroid[2]) < 6.0)
    ]
    assert not _basilica_structurally_sound(no_baldachin)

    # Damage 2: removing one arm of the curved Piazza Colonnade fails symmetric embrace check
    no_west_arm = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and m.centroid[2] < -45.0 and m.centroid[0] < -20.0)
    ]
    assert not _basilica_structurally_sound(no_west_arm)

    # Damage 3: removing paired Corinthian drum columns fails drum check
    no_drum_cols = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and 39.0 <= m.centroid[1] <= 44.0 and 17.5 <= np.hypot(m.centroid[0], m.centroid[2]) <= 20.0 and m.centroid[0] > 0)
    ]
    assert not _basilica_structurally_sound(no_drum_cols)
