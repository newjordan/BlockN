import pytest

from core.architecture.boomtown import CROWNS, LIGHT, PRODUCT, VARIANTS, display_centers
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, crown, variant=VARIANTS[0], seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1], depth=size[2],
                                       variant=variant, seed=seed, parameters={'crown': crown}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('crown', CROWNS)
@pytest.mark.parametrize('variant', VARIANTS)
def test_shopfront(crown, variant):
    parts = build((7.2, 6, 10), crown, variant)
    glass = [p for p in parts if p.role == 'glass']
    assert sorted(p.position[0] for p in glass) == pytest.approx(display_centers(7.2))
    assert all(p.dimensions[0] == pytest.approx(LIGHT) for p in glass)
    full_width = next(p for p in parts if p.role == 'crown' and p.dimensions[0] > 7)
    assert full_width.position[1]+full_width.dimensions[1]/2 == pytest.approx(
        6 if crown == CROWNS[0] else 5.57)


def test_growth_and_seed():
    small = build((5.4, 5.4, 7), CROWNS[1])
    large = build((11, 7, 16), CROWNS[1])
    reroll = build((11, 7, 16), CROWNS[1], seed=7)
    for role in ('glass', 'rafter', 'shingle'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    assert [p.position for p in large if p.role == 'rafter'] != [p.position for p in reroll if p.role == 'rafter']
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    assert all(c.status == 'pass' for c in historic_checks(author_document(request)))
