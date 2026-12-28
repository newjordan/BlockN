"""Structural & negative damage tests for Monreale Cathedral & Arab-Norman Cloister."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_monreale_cloister as mc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("monreale_cloister")())


def test_registry_and_watertight_members():
    assert "monreale_cloister" in STREAMS
    parts = _collect()
    assert len(parts) >= 2000, f"Expected monumental member count >= 2000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("travertine", "slate", "gold", "terracotta", "marble_white", "marble_pink", "oak", "glass_gold"):
        assert counts[req] >= 12, f"Missing/sparse role {req}: {counts[req]}"


def test_polychrome_interlaced_apses_and_golden_mosaics():
    parts = _collect()
    # Verify interlaced Etna-lava blind arcades wrapping the East Apses (`z > 15.5`)
    lava_inlay = [m for r, m in parts if r == "slate" and m.centroid[2] > 15.5]
    assert len(lava_inlay) >= 120, f"Expected rich volcanic-lava interlaced arcade inlay on East Apses, got {len(lava_inlay)}"
    # Verify extensive Byzantine golden mosaic interior lining along the nave clerestory & Pantocrator conch!
    gold_mosaic = [m for r, m in parts if r == "gold" and -18.5 <= m.centroid[2] <= 22.0 and abs(m.centroid[0]) <= 12.5]
    assert len(gold_mosaic) >= 150, f"Expected extensive Byzantine golden mosaic surfaces, got {len(gold_mosaic)}"


def _monreale_structurally_sound(parts):
    """Verify interlaced lava-inlaid East Apses, open gilded timber nave roof trusses, and Arab-Norman twin-column Cloister."""
    # 1. Interlaced volcanic-lava blind arcades on the East Apses (`z > 15.5`)
    lava = [m for r, m in parts if r == "slate" and m.centroid[2] > 15.5]
    if len(lava) < 120:
        return False
    # 2. Open Arab-Norman oak timber roof trusses spanning the golden mosaic nave (`y = 24..30.5`)
    trusses = [m for r, m in parts if r == "oak" and 24.0 <= m.centroid[1] <= 30.5 and abs(m.centroid[0]) <= 6.5]
    if len(trusses) < 40:
        return False
    # 3. Paired twin-column Cloister arcade + Corner Fountain Pavilion (`x > 15.5, y < 6.0`)
    cloister_cols = [
        m for r, m in parts
        if r in ("marble_white", "marble_pink", "gold") and m.centroid[0] >= 15.5 and 1.2 <= m.centroid[1] <= 4.0
    ]
    if len(cloister_cols) < 50:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _monreale_structurally_sound(parts)

    # Damage 1: stripping the interlaced volcanic Etna-lava arcades off the East Apses fails check
    no_lava = [(r, m) for r, m in parts if not (r == "slate" and m.centroid[2] > 15.5)]
    assert not _monreale_structurally_sound(no_lava)

    # Damage 2: removing the open Arab-Norman painted timber nave trusses fails roof check
    no_trusses = [(r, m) for r, m in parts if not (r == "oak" and 24.0 <= m.centroid[1] <= 30.5)]
    assert not _monreale_structurally_sound(no_trusses)

    # Damage 3: removing the paired marble twin-columns from the Arab-Norman Cloister fails cloister check
    no_cloister = [
        (r, m) for r, m in parts
        if not (r in ("marble_white", "marble_pink", "gold") and m.centroid[0] >= 15.5 and 1.2 <= m.centroid[1] <= 4.0)
    ]
    assert not _monreale_structurally_sound(no_cloister)
