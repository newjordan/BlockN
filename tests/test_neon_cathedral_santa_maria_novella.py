"""Structural & negative damage tests for Basilica of Santa Maria Novella, Florence."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_santa_maria_novella as smn
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("santa_maria_novella")())


def test_registry_and_watertight_members():
    assert "santa_maria_novella" in STREAMS
    parts = _collect()
    assert len(parts) >= 2200, f"Expected monumental member count >= 2200, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("marble_white", "marble_green", "travertine", "vault", "terracotta", "gold", "glass_blue", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_campanile_height_and_alberti_harmonic_square():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 68.5, "Florentine Campanile terracotta spire & cross should soar above 68.5 m"
    # Verify Alberti's harmonic 1:1 facade proportion (~24.8 m wide x ~26.2 m to pediment apex)!
    fac = [m for r, m in parts if m.centroid[2] < -20.0 and r in ("marble_white", "marble_green")]
    fv = np.vstack([m.vertices for m in fac])
    width = fv[:, 0].max() - fv[:, 0].min()
    height = fv[:, 1].max() - smn.Y_FLOOR
    assert 24.0 <= width <= 26.5 and 24.5 <= height <= 27.0, f"Expected Alberti 1:1 square facade, got {width:.1f}x{height:.1f}"


def _smn_structurally_sound(parts):
    """Verify Alberti's twin giant S-volute scrolls, polychrome inlaid attic band, and classical triangular pediment."""
    # 1. Twin Giant Polychrome Marble S-Volute Scrolls (`|x| in 6.2..12.5, y in 14.4..21.6, z < -20`)
    scroll_l = [m for r, m in parts if r == "marble_green" and -12.5 <= m.centroid[0] <= -6.2 and 14.4 <= m.centroid[1] <= 21.8 and m.centroid[2] < -20.0]
    scroll_r = [m for r, m in parts if r == "marble_green" and 6.2 <= m.centroid[0] <= 12.5 and 14.4 <= m.centroid[1] <= 21.8 and m.centroid[2] < -20.0]
    if len(scroll_l) < 16 or len(scroll_r) < 16:
        return False
    # 2. Polychrome inlaid Attic Band (`y in 12.2..14.5, z < -20`)
    attic = [m for r, m in parts if r == "gold" and 12.2 <= m.centroid[1] <= 14.5 and m.centroid[2] < -20.0]
    if len(attic) < 9:
        return False
    # 3. Classical Triangular Pediment with golden Renaissance sun medallion (`y in 21.8..27.0, z < -20`)
    ped = [m for r, m in parts if r in ("marble_white", "marble_green", "gold") and 21.8 <= m.centroid[1] <= 27.0 and m.centroid[2] < -20.0]
    if len(ped) < 12:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _smn_structurally_sound(parts)

    # Damage 1: removing Alberti's left giant S-volute scroll fails Renaissance facade transition check
    no_scroll_l = [
        (r, m) for r, m in parts
        if not (r == "marble_green" and -12.5 <= m.centroid[0] <= -6.2 and 14.4 <= m.centroid[1] <= 21.8 and m.centroid[2] < -20.0)
    ]
    assert not _smn_structurally_sound(no_scroll_l)

    # Damage 2: stripping the golden Rucellai emblems from Alberti's horizontal attic band fails check
    no_attic = [(r, m) for r, m in parts if not (r == "gold" and 12.2 <= m.centroid[1] <= 14.5 and m.centroid[2] < -20.0)]
    assert not _smn_structurally_sound(no_attic)

    # Damage 3: removing the classical triangular pediment crowning Alberti's facade fails check
    no_ped = [(r, m) for r, m in parts if not (21.8 <= m.centroid[1] <= 27.0 and m.centroid[2] < -20.0)]
    assert not _smn_structurally_sound(no_ped)
