"""Structural verification and negative damage tests for Matsumoto Crow Castle (Karasu-jo)."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_jp_matsumoto_crow as m
from core.architecture.neon_jp_kigumi import kanawa_tsugi, wedged_nuki_bent
from core.architecture.neon_jp_monuments import builder


def _kanawa_locked(parts, cx, y, cz, width=0.38, height=0.40):
    """Verify the two scarf halves mate at the step and the shachi-sen draw-pin locks the central slot."""
    ma, mb, pin = parts
    # Key pin must span both sides of the scarf beam width and seat squarely in the central keyway
    pin_lo, pin_hi = pin.bounds
    if not (pin_lo[2] < cz - width / 2 and pin_hi[2] > cz + width / 2):
        return False
    # Check pin center aligns with joint center and upper half of beam height
    yc = y + height / 2.0
    if not np.allclose(pin.centroid, [cx, yc + height * 0.105, cz], atol=0.02):
        return False
    # Check both scarf halves share the exact Y and Z beam envelope
    alo, ahi = ma.bounds
    blo, bhi = mb.bounds
    if not (np.isclose(alo[1], y, atol=1e-4) and np.isclose(blo[1], y, atol=1e-4)):
        return False
    if not (np.isclose(ahi[1], y + height, atol=1e-4) and np.isclose(bhi[1], y + height, atol=1e-4)):
        return False
    if not (np.isclose(alo[2], cz - width / 2, atol=1e-4) and np.isclose(blo[2], cz - width / 2, atol=1e-4)):
        return False
    if not (np.isclose(ahi[2], cz + width / 2, atol=1e-4) and np.isclose(bhi[2], cz + width / 2, atol=1e-4)):
        return False
    # Overlap region around cx must be >= 1.3 m (2 * l_out = 1.36 m)
    overlap = min(ahi[0], bhi[0]) - max(alo[0], blo[0])
    if not np.isclose(overlap, 1.36, atol=0.03):
        return False
    # Pin must not collide with shifted scarf faces beyond exact contact tolerance
    # Specifically, the central keyway opening in ma ends at cx - 0.065 and in mb starts at cx + 0.065
    if not (np.isclose(pin_lo[0], cx - 0.065, atol=0.01) and np.isclose(pin_hi[0], cx + 0.065, atol=0.01)):
        return False
    return True


@pytest.mark.parametrize("piece", [0, 1, 2])
@pytest.mark.parametrize("axis", np.eye(3))
def test_kanawa_tsugi_negative_displacement(piece, axis):
    parts = [mesh.copy() for _, mesh in kanawa_tsugi(0.0, 11.0, -7.8, 9.85, axis="x", width=0.38, height=0.40)]
    assert _kanawa_locked(parts, 0.0, 11.0, -7.8)
    parts[piece].apply_translation(0.08 * axis)
    assert not _kanawa_locked(parts, 0.0, 11.0, -7.8)


def test_wedged_nuki_bent_integrity_and_damage():
    parts = [mesh.copy() for _, mesh in wedged_nuki_bent(6.0, -4.0, 7.2, 11.0)]
    assert len(parts) == 7  # 2 pierced posts, 1 shouldered nuki, 4 tapered kusabi wedges
    assert all(p.is_volume for p in parts)
    # Displacing a wedge out of its mortise breaks containment inside the post envelope
    post_lo, post_hi = parts[0].bounds
    wedge = parts[3]
    assert wedge.bounds[0][0] >= post_lo[0] - 1e-6 and wedge.bounds[1][0] <= post_hi[0] + 1e-6
    wedge.apply_translation([0.5, 0.0, 0.0])
    assert not (wedge.bounds[0][0] >= post_lo[0] - 1e-6 and wedge.bounds[1][0] <= post_hi[0] + 1e-6)


def test_matsumoto_crow_monument_structure():
    counts = Counter()
    max_y = -1e9
    min_y = 1e9
    tsukimi_red = 0
    hidden_floor_boards = 0
    for role, mesh in builder("matsumoto_crow")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        min_y = min(min_y, lo[1])
        if role == "vermilion" and lo[0] > 16.0:
            tsukimi_red += 1
        if role == "board" and abs(hi[1] - 15.4) < 0.05 and abs(mesh.centroid[0]) < 8.0:
            hidden_floor_boards += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert counts["shinbashira"] == 6  # 4 in Dai-tenshu + 2 in Inui-ko-tenshu
    assert counts["kanawa_a"] == counts["kanawa_b"] == counts["shachi_sen"] >= 7
    assert counts["shachi"] >= 20  # Shachihoko segments across all three keeps/pavilion
    assert counts["shitami"] >= 140 and counts["plaster"] >= 200
    assert tsukimi_red >= 40, "Tsukimi-yagura must feature vermilion moon-viewing balustrades"
    assert hidden_floor_boards >= 15, "Dai-tenshu must include the hidden 3rd mezzanine floor deck"
    assert max_y > 34.0 and min_y < 0.0
