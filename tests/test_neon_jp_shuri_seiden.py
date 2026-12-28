"""Structural verification and negative damage tests for Shuri-jo Seiden Royal Palace."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_shuri_seiden import SEIDEN_JOINERY_STATION, seiden_dragon_eave_joint
from core.architecture.neon_jp_monuments import builder


def _seiden_eave_locked(parts, cx, y_plate, cz):
    """Verify crimson kanawa-tsugi eaves scarf halves mate cleanly, locked by shachi_sen, supporting gilded bracketry."""
    ka = [m for r, m in parts if r == "kanawa_a"]
    kb = [m for r, m in parts if r == "kanawa_b"]
    pin = [m for r, m in parts if r == "shachi_sen"]
    hijikis = sorted([m for r, m in parts if r == "vermilion"], key=lambda m: m.bounds[0][1])
    if not (len(ka) == 1 and len(kb) == 1 and len(pin) == 1 and len(hijikis) == 2):
        return False
    a, b, p = ka[0], kb[0], pin[0]
    # Exact kanawa scarf overlap & Z/Y bounds
    if not (np.isclose(a.bounds[0][1], y_plate, atol=1e-4)
            and np.isclose(b.bounds[0][1], y_plate, atol=1e-4)
            and np.isclose(a.bounds[0][2], cz - 0.19, atol=1e-4)
            and np.isclose(b.bounds[0][2], cz - 0.19, atol=1e-4)):
        return False
    overlap = min(a.bounds[1][0], b.bounds[1][0]) - max(a.bounds[0][0], b.bounds[0][0])
    if not np.isclose(overlap, 1.36, atol=0.03):
        return False
    # Pin locked at exact center
    if not (np.isclose(p.centroid[0], cx, atol=1e-4)
            and np.isclose(p.centroid[2], cz, atol=1e-4)
            and np.isclose(p.bounds[0][1], y_plate + 0.20, atol=1e-4)):
        return False
    # Lower bracket hijiki centered directly above scarf at y_plate + 0.40 + 0.32 * 0.76
    if not (np.isclose(hijikis[0].centroid[0], cx, atol=1e-4)
            and np.isclose(hijikis[0].bounds[0][1], y_plate + 0.40 + 0.32 * 0.76, atol=1e-3)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "shachi_sen"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_seiden_eave_joint_negative_displacement(target_role, axis):
    sx, sy, sz = SEIDEN_JOINERY_STATION
    parts = [(r, m.copy()) for r, m in seiden_dragon_eave_joint(sx, sy, sz)]
    assert all(m.is_volume for _, m in parts)
    assert _seiden_eave_locked(parts, sx, sy, sz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _seiden_eave_locked(parts, sx, sy, sz)


def test_shuri_seiden_monument_structure():
    counts = Counter()
    max_y = -1e9
    dragon_pillars = 0
    thrones = 0
    for role, mesh in builder("shuri_seiden")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        cx, cy, cz = mesh.centroid
        if role == "gold" and abs(abs(cx) - 3.6) < 0.3 and cz < -9.0 and cy < 6.0:
            dragon_pillars += 1
        if role == "gold" and abs(cx) < 1.2 and 2.5 < cz < 4.5 and 3.0 < cy < 11.0:
            thrones += 1

    total = sum(counts.values())
    assert total >= 4000, f"Expected monumental member count >= 4000, got {total}"
    assert dragon_pillars == 4, f"Expected 4 carved Ryuchu dragon pillars flanking stairs, found {dragon_pillars}"
    assert thrones >= 2, "Must feature both lower & upper gilded Usasuka royal thrones"
    assert max_y > 21.5
