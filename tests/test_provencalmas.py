import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.provencalmas import CORNICES, PRODUCT, VARIANTS, bays
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, cornice, variant=VARIANTS[0], seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1], depth=size[2],
                                       variant=variant, seed=seed, parameters={'cornice': cornice}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('cornice', CORNICES)
@pytest.mark.parametrize('variant', VARIANTS)
def test_cornice_and_openings(cornice, variant):
    parts = build((11, 6.4, 7), cornice, variant)
    tiles = [p for p in parts if p.role == 'genoise' and p.position[2] < 0]
    noses = {p.parameters['tier']: abs(p.position[2])+p.dimensions[2]/2 for p in tiles}
    assert list(noses.values()) == pytest.approx([3.27+.095*i for i in range(CORNICES.index(cornice)+2)])
    lights = [p for p in parts if p.role == 'glass' and p.position[2] < 0]
    assert len(lights) == 2*len(bays(11))-1
    assert all(p.dimensions[0] == pytest.approx(.68) for p in lights)


def test_growth_and_seed():
    small = build((7, 5.8, 10), CORNICES[1])
    large = build((19, 8, 10), CORNICES[1])
    reroll = build((19, 8, 10), CORNICES[1], seed=7)
    for role in ('glass','rafter','genoise'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    assert [p.position for p in large if p.role == 'rafter'] != [p.position for p in reroll if p.role == 'rafter']
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    assert all(c.status == 'pass' for c in historic_checks(author_document(request)))
