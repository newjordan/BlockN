"""Structural & joinery verification tests for Swiss Grubenmann Covered Timber Arch Viaduct."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_grubenmann_bridge as bridge
from core.architecture.neon_timber_monuments import STREAMS, builder


def _verzahnung_fitted(parts):
    """Verify exact sawtooth lamination interlock, clamping hangers, iron straps, bolts & oak wedges."""
    heel, toe, h_f, h_b, strap_t, strap_b, b0, b1, b2, key_l, key_u = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Heel and toe sawtooth laminations share identical X=[-2.1, 2.1] and Z=[-0.28, 0.28] envelopes
    if not (np.allclose(heel.bounds[:, 0], [-2.10, 2.10], atol=1e-5)
            and np.allclose(toe.bounds[:, 0], [-2.10, 2.10], atol=1e-5)
            and np.allclose(heel.bounds[:, 2], [-0.28, 0.28], atol=1e-5)
            and np.allclose(toe.bounds[:, 2], [-0.28, 0.28], atol=1e-5)
            and np.allclose(heel.bounds[:, 1], [-0.42, 0.06], atol=1e-5)
            and np.allclose(toe.bounds[:, 1], [-0.06, 0.42], atol=1e-5)):
        return False

    # Check all 3 vertical sawtooth shear shoulders at x in (-1.50, -0.30, +0.90) coincide between heel & toe
    for tx in (-1.50, -0.30, 0.90):
        hv = heel.vertices[np.isclose(heel.vertices[:, 0], tx, atol=1e-5)]
        tv = toe.vertices[np.isclose(toe.vertices[:, 0], tx, atol=1e-5)]
        if len(hv) < 4 or len(tv) < 4:
            return False
        if not (np.allclose([hv[:, 1].min(), hv[:, 1].max()], [-0.06, 0.06], atol=1e-5)
                and np.allclose([tv[:, 1].min(), tv[:, 1].max()], [-0.06, 0.06], atol=1e-5)):
            return False

    # 2. Twin clamping hanger-posts sit flush against +/- Z faces of the laminated arch (z = +/- 0.28 .. +/- 0.52)
    if not (np.allclose(h_f.bounds[:, 2], [-0.52, -0.28], atol=1e-5)
            and np.allclose(h_b.bounds[:, 2], [0.28, 0.52], atol=1e-5)
            and np.allclose(h_f.bounds[:, :2], [[-0.20, -1.65], [0.20, 1.45]], atol=1e-5)
            and np.allclose(h_b.bounds[:, :2], [[-0.20, -1.65], [0.20, 1.45]], atol=1e-5)):
        return False

    # 3. Forged iron stirrup straps sit flush on top (y=0.42..0.52) & bottom (y=-0.52..-0.42) of laminated rib
    if not (np.allclose(strap_t.bounds, [[-0.22, 0.42, -0.58], [0.22, 0.52, 0.58]], atol=1e-5)
            and np.allclose(strap_b.bounds, [[-0.22, -0.52, -0.58], [0.22, -0.42, 0.58]], atol=1e-5)):
        return False

    # 4. Three transverse through-bolts centered at y in (-0.95, 0.0, +0.95), Z=[-0.64, +0.64]
    for bolt, by in zip((b0, b1, b2), (-0.95, 0.0, 0.95)):
        if not np.allclose(bolt.centroid, [0.0, by, 0.0], atol=1e-4):
            return False

    # 5. Twin opposed folding oak wedges seat directly on top of strap_t (y=0.52..0.66)
    if not (np.allclose(key_l.bounds[:, 0], [-0.18, 0.18], atol=1e-5)
            and np.allclose(key_u.bounds[:, 0], [-0.18, 0.18], atol=1e-5)
            and np.allclose(key_l.bounds[:, 2], [-0.34, 0.34], atol=1e-5)
            and np.allclose(key_u.bounds[:, 2], [-0.34, 0.34], atol=1e-5)
            and np.isclose(key_l.bounds[0, 1], 0.52, atol=1e-5)
            and np.isclose(key_u.bounds[1, 1], 0.66, atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(11))
@pytest.mark.parametrize('axis', np.eye(3))
def test_grubenmann_verzahnung_negative_damage(piece, axis):
    """Displacing any sawtooth lamina, hanger, iron strap, bolt, or wedge must break the fit."""
    parts = [m for _, m in bridge.verzahnung_arch_joint()]
    assert _verzahnung_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _verzahnung_fitted(parts)


def test_grubenmann_54m_viaduct_structure():
    assert 'grubenmann_bridge' in STREAMS
    assert 2.0 * bridge.HALF_SPAN == 54.0

    counts = Counter()
    total = 0
    for role, mesh in builder('grubenmann_bridge')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1

    assert total >= 3200
    # 2 side trusses * 18 bays * 5 laminated arch layers = 180 laminated arch rib segments
    assert counts['archrib'] + counts['archribAlt'] >= 180
    # 2 side trusses * 17 bays * 2 twin clamping posts = 68 vertical hangers
    assert counts['hanger'] == 68
    # Iron stirrups & through-bolts
    assert counts['iron'] == 2 * 17 * 3
    assert counts['bolt'] == 2 * 17 * 3
    # Shingled Swiss roof & oak deck planks
    assert counts['shake'] + counts['larch'] + counts['shakeDark'] == 84 * 12 * 2
    assert counts['board'] + counts['boardAlt'] == 180
