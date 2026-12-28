"""Structural & joinery verification tests for Iwakuni Kintaikyo Five-Span Timber Arch Bridge."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_kintai_archbridge as kintai
from core.architecture.neon_timber_monuments import STREAMS, builder


def _kintai_joint_fitted(parts):
    """Verify exact stepped shear key interlock, transverse kuraki beam, iron hoop & oak wedges."""
    lo, mid, hi, kuraki, iron_b, iron_t, iron_f, iron_k, w_lo, w_hi = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Three staggered cypress arch laminations share exact Z=[-0.17, 0.17] & stepped X envelopes
    if not (np.allclose(lo.bounds, [[-1.80, -0.54, -0.17], [1.50, -0.18, 0.17]], atol=1e-5)
            and np.allclose(mid.bounds, [[-1.50, -0.26, -0.17], [1.80, 0.18, 0.17]], atol=1e-5)
            and np.allclose(hi.bounds, [[-1.20, 0.18, -0.17], [2.00, 0.54, 0.17]], atol=1e-5)):
        return False

    # Check exact interlocking shear key tongue between keta_mid and keta_lo at y=-0.26, x=[-0.35, 0.35]
    lo_notch = lo.vertices[np.isclose(lo.vertices[:, 1], -0.26, atol=1e-5)]
    mid_tongue = mid.vertices[np.isclose(mid.vertices[:, 1], -0.26, atol=1e-5)]
    if not (len(lo_notch) >= 4 and len(mid_tongue) >= 4
            and np.allclose([lo_notch[:, 0].min(), lo_notch[:, 0].max()], [-0.35, 0.35], atol=1e-5)
            and np.allclose([mid_tongue[:, 0].min(), mid_tongue[:, 0].max()], [-0.35, 0.35], atol=1e-5)):
        return False

    # 2. Transverse oak saddle beam (kuraki) seats cleanly in the x=[-0.14, 0.14], y=[0.06, 0.26] cross-slot
    if not np.allclose(kuraki.bounds, [[-0.14, 0.06, -1.35], [0.14, 0.26, 1.35]], atol=1e-5):
        return False

    # 3. Four-piece forged wrought-iron clamping hoop wraps the 3-layer rib pack tightly at x=[0.55, 0.85]
    if not (np.allclose(iron_b.bounds, [[0.55, -0.62, -0.25], [0.85, -0.54, 0.25]], atol=1e-5)
            and np.allclose(iron_t.bounds, [[0.55, 0.64, -0.25], [0.85, 0.72, 0.25]], atol=1e-5)
            and np.allclose(iron_f.bounds, [[0.55, -0.62, -0.25], [0.85, 0.72, -0.17]], atol=1e-5)
            and np.allclose(iron_k.bounds, [[0.55, -0.62, 0.17], [0.85, 0.72, 0.25]], atol=1e-5)):
        return False

    # 4. Twin opposed tapered oak wedges sit inside the iron hoop pocket y=[0.54, 0.64]
    if not (np.allclose(w_lo.bounds[:, 0], [0.54, 0.86], atol=1e-5)
            and np.allclose(w_hi.bounds[:, 0], [0.54, 0.86], atol=1e-5)
            and np.allclose(w_lo.bounds[:, 2], [-0.28, 0.28], atol=1e-5)
            and np.allclose(w_hi.bounds[:, 2], [-0.28, 0.28], atol=1e-5)
            and np.isclose(w_lo.bounds[0, 1], 0.54, atol=1e-5)
            and np.isclose(w_hi.bounds[1, 1], 0.64, atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(10))
@pytest.mark.parametrize('axis', np.eye(3))
def test_kintai_arch_rib_negative_damage(piece, axis):
    """Displacing any arch lamina, kuraki beam, iron hoop bar, or oak wedge must break the fit."""
    parts = [m for _, m in kintai.kintai_arch_rib_joint()]
    assert _kintai_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _kintai_joint_fitted(parts)


def test_kintaikyo_five_span_bridge_structure():
    assert 'kintai_archbridge' in STREAMS
    assert len(kintai.PIER_XS) == 4
    assert len(kintai.RIB_ZS) == 5

    counts = Counter()
    total = 0
    min_x, max_x = np.inf, -np.inf
    for role, mesh in builder('kintai_archbridge')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        min_x = min(min_x, float(mesh.bounds[0, 0]))
        max_x = max(max_x, float(mesh.bounds[1, 0]))

    assert total >= 2750
    assert max_x - min_x >= 180.0
    # 3 central arches * 5 ribs * (multi-layer segmented vault beams) + 2 outer spans
    assert counts['ketaLo'] + counts['ketaMid'] + counts['ketaHi'] >= 1200
    # Iron clamping hoops on all 3 central vaults * 19 stations * 5 ribs = 285 hoops
    assert counts['iron'] == 3 * 19 * 5
    # Stepped pedestrian stair-deck treads & boards across all 5 spans
    assert counts['tread'] + counts['board'] == 3 * 84 + 2 * 64
    assert counts['gold'] >= 30  # Gilded giboshi balustrade finials
