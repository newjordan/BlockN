import pytest

from core.architecture.corncrib import ALLEY, CLEAR, PRODUCT, SCREENS, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, screen, variant=VARIANTS[0], seed=41):
    w, h, d = size
    doc = author_document(BuildRequest(product=PRODUCT, variant=variant, seed=seed,
                                        width=w, height=h, depth=d, parameters={'screen': screen}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('screen', SCREENS)
@pytest.mark.parametrize('variant', VARIANTS)
def test_independent_screens_and_finishes(screen, variant):
    doc = build((8., 6., 10.), screen, variant)
    slats = [p for p in doc.placements if p.role == 'slat']
    for bin_id in (0, 1):
        bin_slats = [p for p in slats if p.parameters['bin'] == bin_id]
        assert bin_slats
        for p in bin_slats:
            assert (p.dimensions[1] > max(p.dimensions[0], p.dimensions[2])) == (screen == SCREENS[1])
    assert all(p.position[1]-p.dimensions[1]/2 >= CLEAR-1e-7 or
               abs(p.position[0])-p.dimensions[0]/2 >= ALLEY/2-1e-7 for p in doc.placements)


@pytest.mark.parametrize('screen', SCREENS)
def test_mixed_envelope_edges_and_growth(screen):
    small = build((6.8, 5.6, 6.), screen)
    large = build((10., 5.6, 16.), screen)
    build((10., 7.2, 6.), screen)
    for role in ('pier', 'slat', 'rafter', 'sheet'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)


def test_seed_and_roll():
    size = (8., 6., 10.)
    a, b = (build(size, SCREENS[0], seed=seed) for seed in (41, 17))
    assert [p.position for p in a.placements if p.role == 'tie'] != [p.position for p in b.placements if p.role == 'tie']
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    assert author_document(request).placements == author_document(request).placements
