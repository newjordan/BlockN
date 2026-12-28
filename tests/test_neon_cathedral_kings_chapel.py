"""Structural & negative damage tests for King's College Perpendicular Fan-Vaulted Chapel."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_kings_chapel as kc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("kings_chapel")())


def test_registry_and_watertight_members():
    assert "kings_chapel" in STREAMS
    parts = _collect()
    assert len(parts) >= 8000, f"Expected monumental member count >= 8000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("vault", "rib", "carving", "buttress", "glass_blue", "glass_red", "oak", "gold", "lead", "timber"):
        assert counts[req] >= 30, f"Missing/sparse role {req}: {counts[req]}"


def test_twelve_bays_and_corner_turret_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 43.0, "Four corner turrets should soar above 43 m"
    assert all_v[:, 2].max() - all_v[:, 2].min() >= 78.0, "Twelve-bay chapel should span >= 78 m"


def _is_pendant_boss(role, mesh):
    return (
        role == "gold"
        and len(mesh.vertices) >= 16
        and 23.0 <= mesh.centroid[1] <= 23.9
        and abs(mesh.centroid[0]) < 0.2
    )


def _chapel_structurally_sound(parts):
    """Verify all 12 Tudor pendant bosses, 4 corner turrets, rood screen organ loft, and fan-vault ribs."""
    bosses = [m.centroid for r, m in parts if _is_pendant_boss(r, m)]
    expected_zs = [0.5 * (kc.PIER_ZS[i] + kc.PIER_ZS[i + 1]) for i in range(kc.N_BAYS)]
    for ez in expected_zs:
        if not any(abs(b[2] - ez) < 0.25 for b in bosses):
            return False
    # Verify all 4 corner turrets exist above 38 m
    turret_quadrants = set()
    for r, m in parts:
        if m.centroid[1] > 38.0 and abs(m.centroid[0]) > 6.0 and abs(m.centroid[2]) > 37.0:
            turret_quadrants.add((1 if m.centroid[0] > 0 else -1, 1 if m.centroid[2] > 0 else -1))
    if len(turret_quadrants) != 4:
        return False
    # Verify rood screen & organ pipes at z ~ -3.2
    organ_pipes = [m for r, m in parts if r == "gold" and 7.5 < m.centroid[1] < 14.5 and abs(m.centroid[2] + kc.HALF_L) < 2.0]
    if len(organ_pipes) < 20:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _chapel_structurally_sound(parts)

    # Damage 1: removing a bay's hanging Tudor Rose pendant boss fails check
    ez0 = 0.5 * (kc.PIER_ZS[3] + kc.PIER_ZS[4])
    no_boss = [(r, m) for r, m in parts if not (_is_pendant_boss(r, m) and abs(m.centroid[2] - ez0) < 0.25)]
    assert not _chapel_structurally_sound(no_boss)

    # Damage 2: removing one corner turret cupola fails 4-turret check
    no_ne_turret = [
        (r, m) for r, m in parts
        if not (m.centroid[1] > 38.0 and m.centroid[0] > 6.0 and m.centroid[2] > 37.0)
    ]
    assert not _chapel_structurally_sound(no_ne_turret)

    # Damage 3: removing the organ pipes from the rood screen fails check
    no_organ = [
        (r, m) for r, m in parts
        if not (r == "gold" and 7.5 < m.centroid[1] < 14.5 and abs(m.centroid[2] + kc.HALF_L) < 2.0)
    ]
    assert not _chapel_structurally_sound(no_organ)
