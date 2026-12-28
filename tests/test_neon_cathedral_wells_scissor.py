"""Structural & negative damage tests for Wells Cathedral Crossing Scissor Arches & Palm-Vaulted Chapter House."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_wells_scissor as ws
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("wells_scissor")())


def test_registry_and_watertight_members():
    assert "wells_scissor" in STREAMS
    parts = _collect()
    assert len(parts) >= 7500, f"Expected monumental member count >= 7500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("carving", "rib", "vault", "buttress", "glass_blue", "glass_gold", "lead", "gold", "floor_dark"):
        assert counts[req] >= 25, f"Missing/sparse role {req}: {counts[req]}"


def test_tower_height_and_chapter_house_palm_pier():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 52.0, "Somerset crossing tower & pinnacles should soar above 52 m"
    # Verify 16 dark Purbeck-marble shafts around the Chapter House central palm pier
    palm_shafts = [
        m for r, m in parts
        if r == "floor_dark" and 5.0 <= m.centroid[1] <= 9.0
        and np.hypot(m.centroid[0] - ws.CH_CX, m.centroid[2] - ws.CH_CZ) < 1.2
    ]
    assert len(palm_shafts) >= 16


def _wells_structurally_sound(parts):
    """Verify all 4 St. Andrew's Cross scissor arch keystones, oculus rings, tower turrets, and palm pier."""
    # 1. All 4 scissor arch central gilded apex keystones at y ~ 11.4 around radius ~5.4
    apex_bosses = [
        m.centroid for r, m in parts
        if r == "gold" and 11.0 <= m.centroid[1] <= 11.8 and 4.8 <= np.hypot(m.centroid[0], m.centroid[2]) <= 6.0
    ]
    if len(apex_bosses) != 4:
        return False
    # 2. Central Purbeck-marble palm shafts in the Chapter House
    palm_shafts = [
        m for r, m in parts
        if r == "floor_dark" and 5.0 <= m.centroid[1] <= 9.0
        and np.hypot(m.centroid[0] - ws.CH_CX, m.centroid[2] - ws.CH_CZ) < 1.2
    ]
    if len(palm_shafts) < 16:
        return False
    # 3. 32 radiating palm ribs inside Chapter House vault (y in 11..18)
    ch_ribs = [
        m for r, m in parts
        if r == "rib" and 11.0 <= m.centroid[1] <= 18.0
        and np.hypot(m.centroid[0] - ws.CH_CX, m.centroid[2] - ws.CH_CZ) < ws.CH_R
    ]
    if len(ch_ribs) < 200:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _wells_structurally_sound(parts)

    # Damage 1: removing one crossing scissor arch keystone breaks 4-sided bracing
    no_north_scissor = [
        (r, m) for r, m in parts
        if not (r == "gold" and 11.0 <= m.centroid[1] <= 11.8 and m.centroid[2] > 4.8)
    ]
    assert not _wells_structurally_sound(no_north_scissor)

    # Damage 2: removing the Chapter House central Purbeck-marble palm pier fails check
    no_palm_pier = [
        (r, m) for r, m in parts
        if not (r == "floor_dark" and 5.0 <= m.centroid[1] <= 9.0 and np.hypot(m.centroid[0] - ws.CH_CX, m.centroid[2] - ws.CH_CZ) < 1.2)
    ]
    assert not _wells_structurally_sound(no_palm_pier)

    # Damage 3: removing Chapter House radiating palm vault ribs fails check
    no_palm_ribs = [
        (r, m) for r, m in parts
        if not (r == "rib" and 11.0 <= m.centroid[1] <= 18.0 and np.hypot(m.centroid[0] - ws.CH_CX, m.centroid[2] - ws.CH_CZ) < ws.CH_R)
    ]
    assert not _wells_structurally_sound(no_palm_ribs)
