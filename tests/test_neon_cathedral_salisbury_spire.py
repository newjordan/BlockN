"""Structural & negative damage tests for Salisbury Cathedral Early-English Crossing Spire."""
from collections import Counter
import numpy as np

from core.architecture import neon_cathedral_salisbury_spire as ss
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("salisbury_spire")())


def test_registry_and_watertight_members():
    assert "salisbury_spire" in STREAMS
    parts = _collect()
    assert len(parts) >= 9000, f"Expected monumental member count >= 9000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    for req in ("limestone", "carving", "vault", "rib", "lead", "timber", "oak", "gold", "floor_dark", "glass_blue"):
        assert counts[req] >= 35, f"Missing/sparse role {req}: {counts[req]}"


def test_spire_height_and_internal_oak_scaffolding():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    assert all_v[:, 1].max() >= 109.0, "Salisbury needle spire & cross should soar above 109 m"
    # Verify internal 14th-century oak scaffolding & mast inside the hollow stone spire (y in 55..102)
    spire_timber = [
        m for r, m in parts
        if r in ("timber", "oak") and 55.0 <= m.centroid[1] <= 102.0 and np.hypot(m.centroid[0], m.centroid[2]) < 5.6
    ]
    assert len(spire_timber) >= 100


def _salisbury_structurally_sound(parts):
    """Verify internal oak spire scaffolding, 4 corner turret pinnacles, and double transepts."""
    # 1. Internal medieval oak scaffolding inside the hollow spire
    spire_timber = [
        m for r, m in parts
        if r in ("timber", "oak") and 55.0 <= m.centroid[1] <= 102.0 and np.hypot(m.centroid[0], m.centroid[2]) < 5.6
    ]
    if len(spire_timber) < 100:
        return False
    # 2. All 4 corner tower turret pinnacles flanking the spire base (y in 58..66)
    quads = set()
    for r, m in parts:
        if 58.0 <= m.centroid[1] <= 66.0 and abs(m.centroid[0]) > 5.0 and abs(m.centroid[2]) > 5.0:
            quads.add((1 if m.centroid[0] > 0 else -1, 1 if m.centroid[2] > 0 else -1))
    if len(quads) != 4:
        return False
    # 3. Both Great West Transept (|x|>18, |z|<6) AND Eastern Choir Transept (|x|>13, 11<z<22)
    west_tr = [m for r, m in parts if abs(m.centroid[0]) > 18.0 and abs(m.centroid[2]) < 6.0]
    east_tr = [m for r, m in parts if abs(m.centroid[0]) > 13.0 and 11.0 < m.centroid[2] < 22.0]
    if len(west_tr) < 40 or len(east_tr) < 40:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _salisbury_structurally_sound(parts)

    # Damage 1: removing internal 14th-century oak scaffolding from the hollow spire fails check
    no_scaff = [
        (r, m) for r, m in parts
        if not (r in ("timber", "oak") and 55.0 <= m.centroid[1] <= 102.0)
    ]
    assert not _salisbury_structurally_sound(no_scaff)

    # Damage 2: removing one corner turret pinnacle fails 4-turret check
    no_turret = [
        (r, m) for r, m in parts
        if not (58.0 <= m.centroid[1] <= 66.0 and m.centroid[0] > 5.0 and m.centroid[2] > 5.0)
    ]
    assert not _salisbury_structurally_sound(no_turret)

    # Damage 3: removing the secondary Eastern Choir Transept fails double-transept check
    no_east_tr = [
        (r, m) for r, m in parts
        if not (abs(m.centroid[0]) > 13.0 and 11.0 < m.centroid[2] < 22.0)
    ]
    assert not _salisbury_structurally_sound(no_east_tr)
