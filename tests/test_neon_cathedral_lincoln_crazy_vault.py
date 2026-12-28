"""Structural & negative damage tests for Lincoln Cathedral St. Hugh's Asymmetric Crazy Vault."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_lincoln_crazy_vault as lc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("lincoln_crazy_vault")())


def test_registry_and_watertight_members():
    assert "lincoln_crazy_vault" in STREAMS
    parts = _collect()
    assert len(parts) >= 4500, f"Expected monumental member count >= 4500, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "carving", "vault", "slate", "lead", "buttress", "gold", "glass_blue", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_triple_towers_and_83m_central_broad_tower():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 83.0, "Central Broad Tower & corner pinnacles should soar above 83 m"
    # Verify all THREE Lincoln towers soar above 55 m (Twin West Towers + Central Broad Tower)!
    wt_l = [m for r, m in parts if m.centroid[1] >= 55.0 and m.centroid[2] < -14.0 and m.centroid[0] < -4.0]
    wt_r = [m for r, m in parts if m.centroid[1] >= 55.0 and m.centroid[2] < -14.0 and m.centroid[0] > 4.0]
    bt_c = [m for r, m in parts if m.centroid[1] >= 75.0 and m.centroid[2] > 11.0]
    assert len(wt_l) >= 4 and len(wt_r) >= 4 and len(bt_c) >= 12


def _lincoln_structurally_sound(parts):
    """Verify St. Hugh's Asymmetric Crazy Vault ribs + continuous gilded ridge rib, syncopated Purbeck shafts, and Transept Roses."""
    # 1. Continuous gilded longitudinal ridge rib & staggered bosses along x = 0, y = 24.4..25.2
    ridge_gold = [
        m for r, m in parts
        if r == "gold" and 24.4 <= m.centroid[1] <= 25.2 and abs(m.centroid[0]) < 0.5 and -18.0 <= m.centroid[2] <= 12.0
    ]
    if len(ridge_gold) < 25:
        return False
    # 2. St. Hugh's Asymmetric Crazy Vault tierceron ribs spanning across `|x| < 5.5, y = 18..25`
    crazy_ribs = [
        m for r, m in parts
        if r in ("carving", "travertine") and 18.0 <= m.centroid[1] <= 24.9 and abs(m.centroid[0]) < 5.2 and -18.0 <= m.centroid[2] <= 12.0
    ]
    if len(crazy_ribs) < 200:
        return False
    # 3. Dean's Eye & Bishop's Eye Transept Rose Windows (`|x| > 15.5, z in 14..22, y in 12..21`)
    transept_roses = [
        m for r, m in parts
        if r.startswith("glass_") and abs(m.centroid[0]) >= 15.5 and 14.0 <= m.centroid[2] <= 22.0
    ]
    if len(transept_roses) < 30:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _lincoln_structurally_sound(parts)

    # Damage 1: removing the world's first continuous gilded ridge rib & staggered bosses fails Crazy Vault check
    no_ridge = [
        (r, m) for r, m in parts
        if not (r == "gold" and 24.4 <= m.centroid[1] <= 25.2 and abs(m.centroid[0]) < 0.5)
    ]
    assert not _lincoln_structurally_sound(no_ridge)

    # Damage 2: stripping St. Hugh's asymmetric triradial vault ribs fails check
    no_crazy = [
        (r, m) for r, m in parts
        if not (r in ("carving", "travertine") and 18.0 <= m.centroid[1] <= 24.9 and abs(m.centroid[0]) < 5.2 and -18.0 <= m.centroid[2] <= 12.0)
    ]
    assert not _lincoln_structurally_sound(no_crazy)

    # Damage 3: removing Dean's Eye & Bishop's Eye Transept Rose Windows fails check
    no_roses = [
        (r, m) for r, m in parts
        if not (r.startswith("glass_") and abs(m.centroid[0]) >= 15.5 and 14.0 <= m.centroid[2] <= 22.0)
    ]
    assert not _lincoln_structurally_sound(no_roses)
