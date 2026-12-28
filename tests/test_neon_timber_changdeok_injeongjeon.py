"""Structural & joinery verification tests for Korean Changdeokgung Injeongjeon Throne Hall."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_changdeok_injeongjeon as hall
from core.architecture.neon_timber_monuments import STREAMS, builder


def _dapo_fitted(parts):
    """Verify exact interlocking cross-lap seating of the Joseon multi-tier dapo bracket set."""
    judo, ch1, sal1, ch2, sal2, *soros = parts
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Judo capital block base y=0, top y=0.22, inner cross-rebate y=0.12
    if not (np.allclose(judo.bounds[:, 1], [0.0, 0.22], atol=1e-5)
            and np.allclose(judo.bounds[:, 0], [-0.26, 0.26], atol=1e-5)
            and np.allclose(judo.bounds[:, 2], [-0.22, 0.22], atol=1e-5)):
        return False

    # 2. Lower cheomcha seats into judo rebate y=0.12, top y=0.36, spans X in [-0.72, 0.72]
    if not (np.allclose(ch1.bounds[:, 1], [0.12, 0.36], atol=1e-5)
            and np.allclose(ch1.bounds[:, 0], [-0.72, 0.72], atol=1e-5)
            and np.allclose(ch1.bounds[:, 2], [-0.10, 0.10], atol=1e-5)):
        return False

    # 3. Lower salmi1 ox-tongue lever seats in ch1 notch (y=0.26, dipping to 0.18 at nose), X=[-0.10, 0.10]
    if not (np.allclose(sal1.bounds[:, 0], [-0.10, 0.10], atol=1e-5)
            and np.allclose(sal1.bounds[:, 1], [0.18, 0.50], atol=1e-5)
            and np.allclose(sal1.bounds[:, 2], [-0.62, 0.96], atol=1e-5)):
        return False

    # 4. Upper cheomcha2 seats in salmi1 top notch y=0.40, top y=0.64, spans X in [-0.96, 0.96]
    if not (np.allclose(ch2.bounds[:, 1], [0.40, 0.64], atol=1e-5)
            and np.allclose(ch2.bounds[:, 0], [-0.96, 0.96], atol=1e-5)
            and np.allclose(ch2.bounds[:, 2], [-0.10, 0.10], atol=1e-5)):
        return False

    # 5. Upper salmi2 ox-tongue lever seats in ch2 notch y=0.54 (nose sweeps down to 0.44, projects to Z=+1.36)
    if not (np.allclose(sal2.bounds[:, 0], [-0.10, 0.10], atol=1e-5)
            and np.allclose(sal2.bounds[:, 1], [0.44, 0.78], atol=1e-5)
            and np.allclose(sal2.bounds[:, 2], [-0.74, 1.36], atol=1e-5)):
        return False

    # 6. Five soro bearing blocks sit flush on arm tips & cantilevered nose
    expected_soros = [
        [-0.58, 0.41, 0.0],
        [ 0.58, 0.41, 0.0],
        [-0.82, 0.69, 0.0],
        [ 0.82, 0.69, 0.0],
        [ 0.00, 0.83, 0.85],
    ]
    if len(soros) != 5:
        return False
    for sr, exp in zip(soros, expected_soros):
        if not np.allclose(sr.centroid, exp, atol=1e-4):
            return False

    return True


@pytest.mark.parametrize('piece', range(10))
@pytest.mark.parametrize('axis', np.eye(3))
def test_injeongjeon_dapo_negative_damage(piece, axis):
    """Displacing any block or ox-tongue lever in the Joseon dapo bracket must break the fit."""
    parts = [m for _, m in hall.dapo_bracket(scale=1.0)]
    assert _dapo_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _dapo_fitted(parts)


def test_injeongjeon_royal_throne_hall_structure():
    assert 'changdeok_injeongjeon' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('changdeok_injeongjeon')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 4500
    assert 22.0 <= max_y <= 25.0
    # Dense lower (22+18=40) + upper (14+10=24) = 64 dapo intercolumnar bracket clusters
    assert counts['judo'] == 64
    assert counts['salmi'] == 64
    assert counts['salmiUpper'] == 64
    # 8 hip ridges (4 lower + 4 upper) * 7 japsang guardian figures = 56 figures
    assert counts['japsang'] == 56
    # Abundant charcoal giwa roof tiles & rolls
    assert counts['giwa'] + counts['giwaDark'] >= 1500
    assert counts['roll'] >= 750
    assert counts['gold'] >= 30
