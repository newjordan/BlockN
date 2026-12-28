"""Structural verification and negative damage tests for Inuyama Castle Cliff-Top River Keep."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_inuyama_tenshu import mawari_en_outrigger_joint
from core.architecture.neon_jp_monuments import builder


def _outrigger_joint_locked(parts, cx, y_beam, cz, beam_h=0.28, out_reach=1.35):
    """Verify Hanegi cantilever seats inside the pierced wall post, braced by Hozue strut, locked by wedge, carrying ledger."""
    hanegi = [m for r, m in parts if r == "kanawa_a"]
    hozue = [m for r, m in parts if r == "kanawa_b"]
    wedge = [m for r, m in parts if r == "kusabi"]
    ledger = [m for r, m in parts if r == "keta"]
    if not (len(hanegi) == len(hozue) == len(wedge) == len(ledger) == 1):
        return False
    hn, hz, w, lg = hanegi[0], hozue[0], wedge[0], ledger[0]
    if not (np.isclose(hn.bounds[0][1], y_beam, atol=1e-4)
            and np.isclose(hn.bounds[1][1], y_beam + beam_h, atol=1e-4)
            and np.isclose(hn.bounds[0][2], cz - out_reach, atol=1e-4)
            and np.isclose(hn.centroid[0], cx, atol=1e-4)):
        return False
    if not (np.isclose(w.bounds[0][1], y_beam + beam_h, atol=1e-4)
            and np.isclose(w.centroid[0], cx, atol=1e-4)
            and np.isclose(w.centroid[2], cz, atol=0.04)):
        return False
    if not (np.isclose(hz.bounds[1][1], y_beam, atol=1e-4)
            and np.isclose(hz.bounds[0][2], cz - out_reach + 0.25, atol=1e-4)
            and np.isclose(hz.centroid[0], cx, atol=1e-4)):
        return False
    if not (np.isclose(lg.bounds[0][1], y_beam + beam_h, atol=1e-4)
            and np.isclose(lg.bounds[0][2], cz - out_reach, atol=1e-4)
            and np.isclose(lg.centroid[0], cx, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "kusabi", "keta"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_mawari_en_outrigger_negative_displacement(target_role, axis):
    parts = [(r, m.copy()) for r, m in mawari_en_outrigger_joint(0.0, 26.85, -2.3)]
    assert all(m.is_volume for _, m in parts)
    assert _outrigger_joint_locked(parts, 0.0, 26.85, -2.3)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _outrigger_joint_locked(parts, 0.0, 26.85, -2.3)


def test_inuyama_tenshu_monument_structure():
    counts = Counter()
    max_y = -1e9
    balcony_rails = 0
    for role, mesh in builder("inuyama_tenshu")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "dark_wood" and 27.0 < mesh.centroid[1] < 28.6:
            balcony_rails += 1

    total = sum(counts.values())
    assert total >= 5000, f"Expected monumental member count >= 5000, got {total}"
    assert balcony_rails >= 80, "Top watchtower must feature wrap-around Mawari-en river balcony"
    assert counts["water"] >= 1 and counts["shinbashira"] == 2
    assert max_y > 37.5
