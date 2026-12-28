"""Structural verification and negative damage tests for Nanzen-ji Sanmon Zen Gate."""
from collections import Counter
import numpy as np
import pytest

from core.architecture.neon_jp_nanzenji_sanmon import TSUMEGUMI_STATION, zenshuyo_tsumegumi_bay
from core.architecture.neon_jp_monuments import builder


def _tsumegumi_bay_seated(parts, cx, y_plate, cz, bay_w=2.8):
    """Verify Kashiranuki tie, wider stepped Daiwa crown plate, kibana nose, and twin continuous Mitesaki brackets align flush."""
    kashira = [m for r, m in parts if r == "kanawa_a"]
    daiwa = [m for r, m in parts if r == "kanawa_b"]
    kibana = [m for r, m in parts if r == "kusabi"]
    odarukis = sorted([m for r, m in parts if r == "odaruki"], key=lambda m: m.centroid[0])
    if not (len(kashira) == 1 and len(daiwa) == 1 and len(kibana) == 1 and len(odarukis) == 2):
        return False
    ka, dw, kb = kashira[0], daiwa[0], kibana[0]
    # Kashiranuki & Daiwa stack flush vertically & center cleanly on (cx, cz)
    if not (np.isclose(ka.bounds[0][1], y_plate, atol=1e-4)
            and np.isclose(ka.bounds[1][1], y_plate + 0.30, atol=1e-4)
            and np.isclose(dw.bounds[0][1], y_plate + 0.30, atol=1e-4)
            and np.isclose(dw.bounds[1][1], y_plate + 0.48, atol=1e-4)
            and np.isclose(ka.centroid[0], cx, atol=1e-4)
            and np.isclose(dw.centroid[0], cx, atol=1e-4)
            and np.isclose(ka.centroid[2], cz, atol=1e-4)
            and np.isclose(dw.centroid[2], cz, atol=1e-4)):
        return False
    # Daiwa must be strictly wider than Kashiranuki in Z to distribute intercolumnar loads
    if not ((dw.bounds[1][2] - dw.bounds[0][2]) > (ka.bounds[1][2] - ka.bounds[0][2]) + 0.12):
        return False
    # Kibana nose pierces kashiranuki cleanly at +0.45 * hw
    hw = bay_w / 2.0
    if not (np.isclose(kb.centroid[0], cx + hw * 0.45, atol=1e-4)
            and np.isclose(kb.bounds[0][1], y_plate + 0.04, atol=1e-4)
            and np.isclose(kb.bounds[0][2], cz - 0.72, atol=1e-4)):
        return False
    # Twin intercolumnar Mitesaki odarukis sit symmetrically at ±0.45 * hw
    if not (np.isclose(odarukis[0].centroid[0], cx - hw * 0.45, atol=1e-4)
            and np.isclose(odarukis[1].centroid[0], cx + hw * 0.45, atol=1e-4)):
        return False
    return True


@pytest.mark.parametrize("target_role", ["kanawa_a", "kanawa_b", "kusabi"])
@pytest.mark.parametrize("axis", np.eye(3))
def test_zenshuyo_tsumegumi_negative_displacement(target_role, axis):
    tx, ty, tz = TSUMEGUMI_STATION
    parts = [(r, m.copy()) for r, m in zenshuyo_tsumegumi_bay(tx, ty, tz)]
    assert all(m.is_volume for _, m in parts)
    assert _tsumegumi_bay_seated(parts, tx, ty, tz)
    for r, m in parts:
        if r == target_role:
            m.apply_translation(0.08 * axis)
            break
    assert not _tsumegumi_bay_seated(parts, tx, ty, tz)


def test_nanzenji_sanmon_monument_structure():
    counts = Counter()
    max_y = -1e9
    lower_pillars = 0
    arhats = 0
    for role, mesh in builder("nanzenji_sanmon")():
        assert mesh.is_volume, f"Non-volume mesh for role={role}"
        counts[role] += 1
        lo, hi = mesh.bounds
        max_y = max(max_y, hi[1])
        if role == "hashira" and lo[1] < 1.2 and hi[1] > 7.5 and abs(mesh.centroid[0]) < 11.6:
            lower_pillars += 1
        if role == "gold" and 9.5 < mesh.centroid[1] < 11.5 and abs(mesh.centroid[0]) > 1.2 and abs(mesh.centroid[2] - 1.8) < 0.4:
            arhats += 1

    total = sum(counts.values())
    assert total >= 5000, f"Expected monumental member count >= 5000, got {total}"
    assert lower_pillars == 18, f"Sanmon open lower passage must stand on 18 giant zelkova columns, found {lower_pillars}"
    assert arhats == 16, f"Upper Gohoro sanctuary must house 16 golden Arhats flanking Shaka, found {arhats}"
    assert counts["odaruki"] >= 40, "Must feature dense continuous Zenshuyo tsumegumi bracketry"
    assert max_y > 22.0
