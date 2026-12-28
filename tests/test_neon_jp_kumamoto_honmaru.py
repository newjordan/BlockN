"""Structural verification and negative damage tests for Kumamoto Castle & Honmaru Goten."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_kigumi import wedged_nuki_bent
from core.architecture.neon_jp_monuments import builder


def _nuki_hozo_wedged(parts, half_span, z, y1, cx=-8.5, post_w=0.36, rise=0.32, tongue=0.18, seat_drop=0.62):
    """Verify shouldered through-tie (nuki) passes through both pierced posts and all 4 tapered wedges seat cleanly."""
    left, right, tie, *wedges = parts
    seat = y1 - seat_drop
    # Check both pierced posts span full height & exact X stations
    if not (np.isclose(left.bounds[0][0], cx - half_span - post_w / 2, atol=1e-4)
            and np.isclose(right.bounds[1][0], cx + half_span + post_w / 2, atol=1e-4)):
        return False
    if not (np.isclose(left.bounds[1][1], y1, atol=1e-4) and np.isclose(right.bounds[1][1], y1, atol=1e-4)):
        return False
    if not (np.isclose(left.centroid[2], z, atol=1e-4) and np.isclose(right.centroid[2], z, atol=1e-4)):
        return False
    # Check through-tie rests directly on the mortise floor (`seat`) and spans outer faces of both posts
    tlo, thi = tie.bounds
    if not (np.isclose(tlo[0], cx - half_span - post_w / 2, atol=1e-4)
            and np.isclose(thi[0], cx + half_span + post_w / 2, atol=1e-4)):
        return False
    if not (np.isclose(tlo[1], seat, atol=1e-4) and np.isclose(tie.centroid[2], z, atol=1e-4)):
        return False
    # Check all 4 tapered wedges fill the exact mortise gap above the tie tongue
    for idx, w in enumerate(wedges):
        sign = -1 if idx < 2 else 1
        wlo, whi = w.bounds
        px_c = cx + sign * half_span
        if not (np.isclose(wlo[0], px_c - post_w / 2, atol=1e-4)
                and np.isclose(whi[0], px_c + post_w / 2, atol=1e-4)):
            return False
        if not (np.isclose(wlo[2], z - tongue / 2, atol=1e-4) and np.isclose(whi[2], z + tongue / 2, atol=1e-4)):
            return False
        if not (wlo[1] >= seat + rise * 0.72 - 1e-4 and whi[1] <= seat + rise + 1e-4):
            return False
    return True


@pytest.mark.parametrize("piece", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("axis", np.eye(3))
def test_wedged_nuki_bent_negative_displacement(piece, axis):
    parts = [
        mesh.copy()
        for _, mesh in wedged_nuki_bent(8.8, -7.2, 10.5, 14.12, cx=-8.5, post_w=0.36, depth=0.36, rise=0.32, tongue=0.18, seat_drop=0.62)
    ]
    assert _nuki_hozo_wedged(parts, 8.8, -7.2, 14.12)
    parts[piece].apply_translation(0.06 * axis)
    assert not _nuki_hozo_wedged(parts, 8.8, -7.2, 14.12)


def test_kumamoto_honmaru_monument_structure():
    counts = Counter()
    max_y = -1e9
    tunnel_obstructions = 0
    shokun_gold = 0
    for role, mesh in builder("kumamoto_honmaru")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        # Verify the sunken Kuragari-tsuro stone tunnel (x in [14.4, 18.6], y in [0.4, 5.8], z in [-8, 8]) is clear!
        if (hi[0] > 14.4 and lo[0] < 18.6 and hi[1] > 0.4 and lo[1] < 5.8 and hi[2] > -8.0 and lo[2] < 8.0):
            tunnel_obstructions += 1
        if role in ("gold", "screen", "coffer") and mesh.centroid[0] > 11.5 and 7.4 < mesh.centroid[1] < 12.2:
            shokun_gold += 1

    total = sum(counts.values())
    assert total >= 5000, f"Expected monumental member count >= 5000, got {total}"
    assert tunnel_obstructions == 0, f"Kuragari-tsuro underground tunnel must be clear, found {tunnel_obstructions}"
    assert shokun_gold >= 18, "Honmaru Goten must contain gilded Shokun-no-ma state chamber"
    assert counts["ishi"] >= 1000, "Must feature sweeping multi-course musha-gaeshi stone walls"
    assert counts["shitami"] >= 140
    assert max_y > 36.0
