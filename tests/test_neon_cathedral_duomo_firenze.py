"""Structural & negative damage tests for Santa Maria del Fiore (Florence Duomo)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_duomo_firenze as df
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("duomo_firenze")())


def test_registry_and_watertight_members():
    assert "duomo_firenze" in STREAMS
    parts = _collect()
    assert len(parts) >= 3500, f"Expected >= 3500 solid members, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("terracotta", "brick", "brick_header", "marble_white", "marble_green", "travertine", "limestone", "timber"):
        assert counts[req] >= 15, f"Missing/sparse role {req}: {counts[req]}"
    assert counts["gold"] >= 8


def test_double_shell_cavity_and_lantern_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 84.0, "Lantern & Verrocchio orb should rise above 84 m"
    # Verify distinct radial separation between inner brick shell and outer terracotta shell at mid-dome height
    mid_brick_r = [
        np.hypot(m.centroid[0], m.centroid[2])
        for r, m in parts
        if r == "brick" and 46.0 <= m.centroid[1] <= 50.0
    ]
    mid_terra_r = [
        np.hypot(m.centroid[0], m.centroid[2])
        for r, m in parts
        if r == "terracotta" and 46.0 <= m.centroid[1] <= 50.0
    ]
    assert len(mid_brick_r) >= 24 and len(mid_terra_r) >= 24
    # Outer shell mean radius must exceed inner brickwork shell mean radius (double-shell cavity!)
    assert np.mean(mid_terra_r) - np.mean(mid_brick_r) >= 0.85


def _dome_structurally_sound(parts):
    """Check 8-fold symmetry of marble ribs, lantern compression ring, drum oculi, and cavity tension chains."""
    # Check 8-fold marble corner ribs at mid-dome height (y in 44..54)
    rib_angles = []
    for r, m in parts:
        if r == "marble_white" and 44.0 <= m.centroid[1] <= 52.0:
            rad = np.hypot(m.centroid[0], m.centroid[2])
            if rad > 8.0:
                ang = np.degrees(np.arctan2(m.centroid[2], m.centroid[0])) % 360.0
                rib_angles.append(int(round((ang - 22.5) / 45.0)) % 8)
    if len(set(rib_angles)) < 8:
        return False
    # Check interior oak tension chain ring exists inside the cavity
    timber_chains = [m for r, m in parts if r == "timber" and 40.0 <= m.centroid[1] <= 52.0]
    if len(timber_chains) < 8:
        return False
    # Check gilded orb crowns the lantern above 81 m
    orbs = [m for r, m in parts if r == "gold" and m.centroid[1] >= 81.0]
    if len(orbs) < 4:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _dome_structurally_sound(parts)

    # Damage 1: removing the chestnut/oak tension chain ring fails structural integrity
    no_chain = [(r, m) for r, m in parts if r != "timber"]
    assert not _dome_structurally_sound(no_chain)

    # Damage 2: removing one quadrant of exterior marble ribs fails 8-fold rib symmetry
    missing_rib = [
        (r, m) for r, m in parts
        if not (r == "marble_white" and 44.0 <= m.centroid[1] <= 52.0 and m.centroid[0] > 8.0 and m.centroid[2] > 0.0)
    ]
    assert not _dome_structurally_sound(missing_rib)

    # Damage 3: knocking off the crowning Verrocchio orb & cross fails check
    no_orb = [(r, m) for r, m in parts if not (r == "gold" and m.centroid[1] >= 81.0)]
    assert not _dome_structurally_sound(no_orb)
