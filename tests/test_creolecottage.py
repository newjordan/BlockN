import pytest

from core.architecture.creolecottage import FRONTS, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, front, finish=VARIANTS[0], seed=41):
    w, h, d = size
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                        seed=seed, variant=finish, parameters={'front': front}))
    low, high = extent(doc.placements)
    assert high-low == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('finish', VARIANTS)
@pytest.mark.parametrize('front', FRONTS)
def test_facade_and_roof(front, finish):
    doc = build((8, 5.6, 8), front, finish)
    assert {p.parameters['face'] for p in doc.placements if p.role == 'shingle'} == {'kick', 'street', 'yard'}
    thresholds = [p for p in doc.placements if p.role == 'threshold']
    assert len(thresholds) == (4 if front == FRONTS[1] else 2)
    assert all(p.dimensions[0] == pytest.approx(1.04) for p in thresholds)
    # Clear height measured between threshold and façade head casing.
    for p in thresholds:
        heads = [q for q in doc.placements if q.role == 'trim'
                 and q.position[0] == pytest.approx(p.position[0]) and q.position[2] < -2]
        assert len(heads) == 1
        assert heads[0].position[1]-heads[0].dimensions[1]/2-.20 == pytest.approx(2.14)


def test_growth_and_seeded_pitch():
    small = build((7, 5.1, 6), FRONTS[1])
    large = build((12, 6.5, 11), FRONTS[1])
    build((12, 5.1, 11), FRONTS[0], seed=7)
    for role in ('threshold', 'board', 'rafter', 'shingle'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    rerolled = build((7, 5.1, 6), FRONTS[1], seed=17)
    assert [p.position for p in small.placements if p.role == 'rafter'] != [p.position for p in rerolled.placements if p.role == 'rafter']
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    assert not [c.code for c in historic_checks(author_document(request)) if c.status != 'pass']
