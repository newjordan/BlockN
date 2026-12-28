"""Structural & negative damage tests for Abbey of Fontenay (Cistercian Burgundy)."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_fontenay_abbey as fa
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("fontenay_abbey")())


def test_registry_and_watertight_members():
    assert "fontenay_abbey" in STREAMS
    parts = _collect()
    assert len(parts) >= 1400, f"Expected monumental member count >= 1400, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "limestone", "carving", "vault", "terracotta", "oak", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_bernardine_no_stone_tower_and_six_east_windows():
    parts = _collect()
    # St. Bernard's Rule forbade tall stone bell towers — verify no limestone/travertine rises above 24 m!
    stone_max = max(m.vertices[:, 1].max() for r, m in parts if r in ("travertine", "limestone"))
    assert stone_max <= 24.0, f"Cistercian austerity rule violated: stone tower height {stone_max:.1f} m > 24 m"
    # Verify iconic Double-Triad of 6 Round-Arched East Sanctuary Windows (`z > 16.5`)!
    east_wins = [m for r, m in parts if r == "glass_gold" and m.centroid[2] >= 16.5]
    assert len(east_wins) == 6, f"Expected Fontenay's iconic 6 East Sanctuary Trinity windows, got {len(east_wins)}"


def _fontenay_structurally_sound(parts):
    """Verify continuous pointed barrel vault, transverse side-aisle barrel vaults, cloister arcades, and hydraulic forge waterwheel."""
    # 1. Continuous pointed nave barrel vault (`|x| < 4.5, y in 10.6..17.2`)
    nave_bv = [m for r, m in parts if r == "vault" and 10.6 <= m.centroid[1] <= 17.2 and abs(m.centroid[0]) <= 4.5]
    if len(nave_bv) < 50:
        return False
    # 2. Perpendicular transverse side-aisle barrel vaults (`|x| in 4.8..9.6, y in 8.4..12.5`)
    aisle_tv = [m for r, m in parts if r == "vault" and 8.4 <= m.centroid[1] <= 12.6 and 4.8 <= abs(m.centroid[0]) <= 9.6]
    if len(aisle_tv) < 80:
        return False
    # 3. Wooden overshot waterwheel beside the Cistercian Hydraulic Forge (`z < -22.5, x in 18..24`)
    wheel = [m for r, m in parts if r == "oak" and m.centroid[2] < -22.5 and 18.0 <= m.centroid[0] <= 24.0]
    if len(wheel) < 20:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _fontenay_structurally_sound(parts)

    # Damage 1: removing the continuous pointed nave barrel vault fails abbey church check
    no_nave_bv = [(r, m) for r, m in parts if not (r == "vault" and 10.6 <= m.centroid[1] <= 17.2 and abs(m.centroid[0]) <= 4.5)]
    assert not _fontenay_structurally_sound(no_nave_bv)

    # Damage 2: removing Fontenay's perpendicular transverse aisle barrel vaults fails lateral thrust support check
    no_aisle_tv = [(r, m) for r, m in parts if not (r == "vault" and 8.4 <= m.centroid[1] <= 12.6 and 4.8 <= abs(m.centroid[0]) <= 9.6)]
    assert not _fontenay_structurally_sound(no_aisle_tv)

    # Damage 3: removing the hydraulic forge's wooden overshot waterwheel fails monastic forge check
    no_wheel = [(r, m) for r, m in parts if not (r == "oak" and m.centroid[2] < -22.5 and 18.0 <= m.centroid[0] <= 24.0)]
    assert not _fontenay_structurally_sound(no_wheel)
