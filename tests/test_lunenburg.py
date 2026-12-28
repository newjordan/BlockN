import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.lunenburg import CROWNS, PRODUCT, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, crown, variant=VARIANTS[0], seed=41):
    w, h, d = size
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                        variant=variant, seed=seed, parameters={'crown': crown}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('crown', CROWNS)
@pytest.mark.parametrize('variant', VARIANTS)
def test_combinations(crown, variant):
    doc = build((9, 7.8, 8), crown, variant)
    bump_roof = [p for p in doc.placements if p.role == 'shingle' and p.parameters['roof'] == 'bump']
    assert bump_roof
    assert any(p.parameters["face"] == "front" for p in bump_roof) == (crown == CROWNS[1])
    entry_jambs = sorted(p.position[0] for p in doc.placements if p.role == 'casing'
                         and p.dimensions[1] == pytest.approx(2.08))
    assert entry_jambs == pytest.approx([-.5125, .5125])


@pytest.mark.parametrize('crown', CROWNS)
def test_growth_and_envelope(crown):
    small = build((7, 7.2, 7), crown)
    large = build((13, 9, 12), crown)
    build((13, 7.2, 7), crown)
    build((7, 9, 12), crown)
    for role in ('pane', 'clapboard', 'rafter', 'shingle'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)


def test_seed_and_roll():
    size = (9, 8.4, 8)
    a, b = (build(size, CROWNS[0], seed=seed) for seed in (41, 17))
    assert [p.position for p in a.placements if p.role == 'rafter'] != [p.position for p in b.placements if p.role == 'rafter']
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    doc = author_document(request)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
