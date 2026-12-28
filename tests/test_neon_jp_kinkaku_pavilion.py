"""Structural verification and negative damage tests for Kinkaku-ji Golden Pavilion."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_kigumi import ari_tsugi, mitesaki_bracket
from core.architecture.neon_jp_monuments import builder


def _ari_tsugi_mated(parts, cx, y, cz, width=0.34, height=0.38):
    """Verify male dovetail tenon (ari_o) seats flush inside female mortise socket (ari_me)."""
    male, female = parts
    mlo, mhi = male.bounds
    flo, fhi = female.bounds
    # Exact shared Y and Z beam envelope
    if not (np.isclose(mlo[1], y, atol=1e-4) and np.isclose(flo[1], y, atol=1e-4)):
        return False
    if not (np.isclose(mhi[1], y + height, atol=1e-4) and np.isclose(fhi[1], y + height, atol=1e-4)):
        return False
    if not (np.isclose(mlo[2], cz - width / 2, atol=1e-4) and np.isclose(flo[2], cz - width / 2, atol=1e-4)):
        return False
    if not (np.isclose(mhi[2], cz + width / 2, atol=1e-4) and np.isclose(fhi[2], cz + width / 2, atol=1e-4)):
        return False
    # Exact dovetail overlap length (2 * l_cut = 0.56 m centered at cx)
    if not (np.isclose(mhi[0], cx + 0.28, atol=1e-4) and np.isclose(flo[0], cx - 0.28, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("piece", [0, 1])
@pytest.mark.parametrize("axis", np.eye(3))
def test_ari_tsugi_negative_displacement(piece, axis):
    parts = [mesh.copy() for _, mesh in ari_tsugi(0.0, 11.78, -3.60, 4.42, axis="x", width=0.34, height=0.38)]
    assert _ari_tsugi_mated(parts, 0.0, 11.78, -3.60)
    parts[piece].apply_translation(0.06 * axis)
    assert not _ari_tsugi_mated(parts, 0.0, 11.78, -3.60)


def test_mitesaki_bracket_with_odaruki():
    parts = list(mitesaki_bracket(0.0, 12.16, -3.60, -1, tiers=2, step=0.44, scale=0.72))
    roles = Counter(r for r, _ in parts)
    assert all(m.is_volume for _, m in parts)
    assert roles["masu"] >= 5 and roles["hijiki"] == 2 and roles["odaruki"] == 1


def test_kinkaku_pavilion_monument_structure():
    counts = Counter()
    max_y = -1e9
    tsuridono_parts = 0
    phoenix_high = 0
    katomado_frames = 0
    for role, mesh in builder("kinkaku_pavilion")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if mesh.centroid[0] < -7.5 and abs(mesh.centroid[2]) < 3.5 and hi[1] < 6.5:
            tsuridono_parts += 1
        if role == "gold" and hi[1] > 18.2:
            phoenix_high += 1
        if role == "dark_wood" and 8.5 < mesh.centroid[1] < 12.1 and abs(mesh.centroid[0]) < 4.5:
            katomado_frames += 1

    total = sum(counts.values())
    assert total >= 3500, f"Expected monumental member count >= 3500, got {total}"
    assert counts["ari_o"] == counts["ari_me"] == 2
    assert counts["odaruki"] == 16
    assert tsuridono_parts >= 40, "Must include projecting west tsuridono fishing deck"
    assert katomado_frames >= 80, "Floor 3 must feature arched cusped katomado flame windows"
    assert phoenix_high >= 8, "Pyramidal roof must be crowned by sculpted golden Ho-o phoenix"
    assert max_y > 19.5
