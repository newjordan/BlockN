import pytest

from core.architecture.guimard import CANOPIES, PRODUCT, VARIANTS, grid
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def checked(request, size):
    doc = author_document(request)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('canopy', CANOPIES)
@pytest.mark.parametrize('variant', VARIANTS)
def test_independent_canopy_and_finish(canopy, variant):
    size = (4.6, 4.5, 6.6)
    doc = checked(BuildRequest(product=PRODUCT, variant=variant, seed=41,
                               parameters={'canopy': canopy}), size)
    panes = [p for p in doc.placements if p.role == 'glazing']
    wings, bays = grid(size[0]/2, size[2])
    assert len(panes) == 2*wings*bays
    assert all(p.substance == 'window-glass' and p.material[3] < 255 for p in panes)
    # At the low point of each wing the outer edge turns back upwards.
    row = sorted((p for p in panes if p.parameters['wing'] == 1 and p.parameters['bay'] == 0),
                 key=lambda p: p.position[0])
    assert row[-1].position[1] > row[-2].position[1]


def test_growth_and_seed():
    def build(size, seed):
        w,h,d = size
        request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=seed,
                               parameters={'canopy': CANOPIES[1]})
        parts = checked(request, size).placements
        return [p for p in parts if p.role == 'glazing'], {p.position[1]+p.dimensions[1]/2
                                                         for p in parts if p.role == 'tread'}
    small, short_steps = build((3.6,4.,5.), 41)
    large, long_steps = build((6.,5.5,9.), 41)
    reroll, _ = build((6.,5.5,9.), 19)
    assert len(large) > len(small)
    assert sorted(short_steps) == pytest.approx(sorted(long_steps))
    assert [p.position for p in large] != [p.position for p in reroll]
    request = roll_request(PRODUCT, 19)
    checked(request, (request.width, request.height, request.depth))
