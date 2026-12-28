from collections import Counter
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.railwatertower import BRACING, PRODUCT, VARIANTS, layout
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(bracing, finish, size=(7.,11.,7.)):
    w,h,d = size
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish, width=w,
                                        height=h, depth=d, parameters={'trestle-bracing': bracing}))


@pytest.mark.parametrize('bracing,finish', list(product(BRACING, VARIANTS)))
def test_independent_trestle_and_finish(bracing, finish):
    doc = build(bracing, finish)
    count = Counter(p.role for p in doc.placements)
    assert count['brace'] == 4*layout(11)[1]*(2 if bracing == BRACING[0] else 1)
    assert next(p for p in doc.placements if p.role == 'hoop').material[:3] == (
        (44,48,49) if finish == VARIANTS[0] else (105,64,45))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']


def test_dimensions_and_modular_growth():
    counts = []
    for size in ((5.5,8.,5.5), (9.,16.,9.)):
        doc = build(BRACING[0],VARIANTS[0],size)
        lo,hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][role] > counts[0][role] for role in ('post','brace','stave','hoop','roof'))


def test_roll_and_missing_brace():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    doc = author_document(request)
    assert doc.placements == author_document(request).placements
    doc.placements.remove(next(p for p in doc.placements if p.role == 'brace'))
    check = next(c for c in historic_checks(doc) if c.code == 'railwatertower.complete_bracing')
    assert check.status != 'pass'
