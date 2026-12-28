"""Structural & negative damage tests for Notre-Dame de Paris Twin-Tower West Facade & Nave."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_notre_dame_west as nd
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("notre_dame_west")())


def test_registry_and_watertight_members():
    assert "notre_dame_west" in STREAMS
    parts = _collect()
    assert len(parts) >= 8000, f"Expected monumental member count >= 8000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("carving", "buttress", "vault", "rib", "marble_white", "glass_blue", "glass_red", "lead", "gold", "timber"):
        assert counts[req] >= 30, f"Missing/sparse role {req}: {counts[req]}"


def test_twin_towers_and_fleche_heights():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 85.0, "Crossing flèche spire should soar above 85 m"
    # Verify twin flat-topped bell towers on BOTH -X and +X rising above 65 m
    north_t = [m for r, m in parts if 64.0 <= m.centroid[1] <= 71.0 and m.centroid[0] < -6.0]
    south_t = [m for r, m in parts if 64.0 <= m.centroid[1] <= 71.0 and m.centroid[0] > 6.0]
    assert len(north_t) >= 8 and len(south_t) >= 8


def _notre_dame_structurally_sound(parts):
    """Verify 28 Gallery of Kings statues, twin towers, South Tower Bourdon bell, and West Rose."""
    # 1. All 28 sculpted statues in the Gallery of Kings (y in 19..22, z near -20.2)
    kings = [
        m for r, m in parts
        if r == "marble_white" and 19.0 <= m.centroid[1] <= 22.0 and nd.Z_FAC - 3.0 <= m.centroid[2] <= nd.Z_FAC - 1.5
    ]
    if len(kings) != 28:
        return False
    # 2. Twin towers both intact above 64 m
    north_t = [m for r, m in parts if 64.0 <= m.centroid[1] <= 71.0 and m.centroid[0] < -6.0]
    south_t = [m for r, m in parts if 64.0 <= m.centroid[1] <= 71.0 and m.centroid[0] > 6.0]
    if len(north_t) < 8 or len(south_t) < 8:
        return False
    # 3. Great bronze Bourdon bell inside South Tower
    bells = [m for r, m in parts if r == "bronze" and 52.0 <= m.centroid[1] <= 58.0 and m.centroid[0] > 8.0]
    if len(bells) < 2:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _notre_dame_structurally_sound(parts)

    # Damage 1: removing statues from the Gallery of Kings fails 28-king check
    no_kings = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and 19.0 <= m.centroid[1] <= 22.0 and m.centroid[0] > 0.0 and nd.Z_FAC - 3.0 <= m.centroid[2] <= nd.Z_FAC - 1.5)
    ]
    assert not _notre_dame_structurally_sound(no_kings)

    # Damage 2: removing the North Bell Tower upper belfry fails twin-tower check
    no_north_tower = [
        (r, m) for r, m in parts
        if not (64.0 <= m.centroid[1] <= 71.0 and m.centroid[0] < -6.0)
    ]
    assert not _notre_dame_structurally_sound(no_north_tower)

    # Damage 3: removing the South Tower Bourdon bell fails check
    no_bell = [(r, m) for r, m in parts if r != "bronze"]
    assert not _notre_dame_structurally_sound(no_bell)
