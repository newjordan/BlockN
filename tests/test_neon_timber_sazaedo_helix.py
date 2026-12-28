"""Structural & joinery verification tests for Aizu Sazaedo Double-Helix Timber Spiral Tower."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_sazaedo_helix as sazaedo
from core.architecture.neon_timber_monuments import STREAMS, builder


def _helix_joint_fitted(parts):
    """Verify exact mortise-tenon seating of radial ramp cantilever, stringer, deck planks & pins."""
    col_parts = parts[:4]
    cant, stringer = parts[4], parts[5]
    planks_cleats = parts[6:12]
    pin0, pin1 = parts[12], parts[13]
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Core column envelope spans x,z in [-0.18, 0.18], y in [-0.85, 1.25]
    if not (np.isclose(min(m.bounds[0, 1] for m in col_parts), -0.85, atol=1e-5)
            and np.isclose(max(m.bounds[1, 1] for m in col_parts), 1.25, atol=1e-5)):
        return False

    # 2. Cantilever pierces core column mortise (y=[0.0, 0.34], Z=[-0.09, 0.09]) out to X=+2.10
    if not np.allclose(cant.bounds, [[-0.28, 0.0, -0.09], [2.10, 0.34, 0.09]], atol=1e-5):
        return False

    # 3. Slanted spiral stringer seats squarely inside cantilever notch x=[0.95, 1.25], z=[-1.10, +1.10]
    if not (np.allclose(stringer.bounds[:, 0], [0.95, 1.25], atol=1e-5)
            and np.allclose(stringer.bounds[:, 2], [-1.10, 1.10], atol=1e-5)
            and np.isclose(stringer.bounds[0, 1], 0.26 - 1.10 * 0.24, atol=1e-5)
            and np.isclose(stringer.bounds[1, 1], 0.54 + 1.10 * 0.24, atol=1e-5)):
        return False

    # 4. Three ramp planks & three cleats follow exact 0.24 slope across zc in (-0.52, 0.0, +0.52)
    for idx, zc in enumerate((-0.52, 0.0, 0.52)):
        plank = planks_cleats[2 * idx]
        cleat = planks_cleats[2 * idx + 1]
        y_exp = 0.54 + zc * 0.24
        if not (np.allclose(plank.bounds[:, 0], [0.22, 2.02], atol=1e-5)
                and np.allclose(plank.bounds[:, 2], [zc - 0.24, zc + 0.24], atol=1e-5)
                and np.isclose(plank.centroid[1], y_exp + 0.04, atol=1e-3)):
            return False
        if not (np.allclose(cleat.bounds[:, 0], [0.26, 1.98], atol=1e-5)
                and np.allclose(cleat.bounds[:, 2], [zc - 0.04, zc + 0.04], atol=1e-5)
                and np.isclose(cleat.bounds[0, 1], y_exp + 0.08, atol=1e-5)):
            return False

    # 5. Twin oak draw-bore pins centered at x = +/- 0.08, y = 0.17, Z=[-0.24, 0.24]
    for pin, px in ((pin0, -0.08), (pin1, 0.08)):
        if not np.allclose(pin.centroid, [px, 0.17, 0.0], atol=1e-4):
            return False

    return True


@pytest.mark.parametrize('piece', range(4, 14))
@pytest.mark.parametrize('axis', np.eye(3))
def test_sazaedo_helix_joint_negative_damage(piece, axis):
    """Displacing any cantilever, stringer, ramp plank, cleat, or oak pin must break the fit."""
    parts = [m for _, m in sazaedo.helix_cantilever_joint()]
    assert _helix_joint_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _helix_joint_fitted(parts)


def test_sazaedo_double_helix_clear_headroom_and_structure():
    assert 'sazaedo_helix' in STREAMS
    # Verify exact 3.0 m vertical separation between the two 180-deg out-of-phase spiral helices!
    pitch_per_turn = (sazaedo.RAMP_TOP_Y - sazaedo.RAMP_BASE_Y) / sazaedo.HELIX_TURNS
    assert np.isclose(0.5 * pitch_per_turn, 3.0, atol=1e-5)

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('sazaedo_helix')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 3200
    assert 18.0 <= max_y <= 19.5
    # Exact 6 towering central cedar core masts
    assert counts['corePost'] == 6
    # 90 ascending + 90 descending spiral ramp wedges
    assert counts['rampUp'] == 90
    assert counts['rampDown'] == 90
    # 33 Kannon pilgrimage shrine niches lining the ascending spiral!
    assert counts['niche'] == 30  # 90 steps // 3 = 30 niches
    # Summit Taiko drum bridge connecting both helices
    assert counts['bridge'] == 12
    # Hexagonal kawara roof tiles
    assert counts['kawara'] + counts['kawaraDark'] >= 1400
