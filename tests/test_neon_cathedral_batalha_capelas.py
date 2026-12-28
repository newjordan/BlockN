"""Structural & negative damage tests for Batalha Monastery & Capelas Imperfeitas."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_batalha_capelas as bc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("batalha_capelas")())


def test_registry_and_watertight_members():
    assert "batalha_capelas" in STREAMS
    parts = _collect()
    assert len(parts) >= 4000, f"Expected monumental member count >= 4000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "carving", "vault", "buttress", "gold", "glass_blue", "glass_gold", "glass_red"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_roofless_rotunda_open_to_sky():
    parts = _collect()
    # Verify the iconic roofless Capelas Imperfeitas Octagon is genuinely OPEN TO THE SKY at its center (zero roof/vault at r < 7.5, y > 2.0)!
    roof_over_center = [
        m for r, m in parts
        if m.centroid[1] > 2.0 and np.hypot(m.centroid[0], m.centroid[2] - bc.Z_ROT) < 7.5
    ]
    assert len(roof_over_center) == 0, f"Capelas Imperfeitas center must remain open to the sky, found {len(roof_over_center)} blocking meshes"


def _batalha_structurally_sound(parts):
    """Verify 8 colossal bundled Manueline piers, 7 radiating royal chapel tombs, and Mateus Fernandes's 15 m Lace Portal."""
    # 1. 8 Colossal bundled Manueline piers with 12 cable ribs each (`r ~ 10.2` around Z_ROT, `y = 10..26`)
    cable_ribs = [
        m for r, m in parts
        if r == "carving"
        and 10.0 <= m.centroid[1] <= 26.0
        and 8.5 <= np.hypot(m.centroid[0], m.centroid[2] - bc.Z_ROT) <= 12.0
    ]
    if len(cable_ribs) < 80:
        return False
    # 2. 7 Royal sculpted limestone/gilt tombs inside the 7 radiating chapels around the rotunda (`y = 0.9..2.5, r in 10.5..13.5`)
    tombs = [
        m for r, m in parts
        if r == "marble_white"
        and 0.8 <= m.centroid[1] <= 2.5
        and 10.0 <= np.hypot(m.centroid[0], m.centroid[2] - bc.Z_ROT) <= 13.8
    ]
    if len(tombs) < 6:
        return False
    # 3. Mateus Fernandes's 15 m Lace Portal on the West face of the rotunda (`z in 8.5..11.5, |x| < 5, y in 8..17`)
    portal = [
        m for r, m in parts
        if r in ("carving", "gold")
        and 8.5 <= m.centroid[2] <= 11.5
        and abs(m.centroid[0]) <= 5.0
        and 8.0 <= m.centroid[1] <= 17.0
    ]
    if len(portal) < 40:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _batalha_structurally_sound(parts)

    # Damage 1: stripping the Manueline cable-carved colonnettes off the 8 giant rotunda piers fails check
    no_cables = [
        (r, m) for r, m in parts
        if not (r == "carving" and 10.0 <= m.centroid[1] <= 26.0 and 8.5 <= np.hypot(m.centroid[0], m.centroid[2] - bc.Z_ROT) <= 12.0)
    ]
    assert not _batalha_structurally_sound(no_cables)

    # Damage 2: removing the 7 royal tombs inside the radiating chapels fails check
    no_tombs = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and 0.8 <= m.centroid[1] <= 2.5 and 10.0 <= np.hypot(m.centroid[0], m.centroid[2] - bc.Z_ROT) <= 13.8)
    ]
    assert not _batalha_structurally_sound(no_tombs)

    # Damage 3: removing Mateus Fernandes's 15 m Lace Portal fails check
    no_portal = [
        (r, m) for r, m in parts
        if not (r in ("carving", "gold") and 8.5 <= m.centroid[2] <= 11.5 and abs(m.centroid[0]) <= 5.0 and 8.0 <= m.centroid[1] <= 17.0)
    ]
    assert not _batalha_structurally_sound(no_portal)
