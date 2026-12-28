from collections import Counter
from itertools import product

import pytest

from core.architecture.diaolou import Diaolou, PRODUCT, PROFILES, VARIANTS, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(profile, finish, size=(7., 16., 8.)):
    w, h, d = size
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                        width=w, height=h, depth=d, parameters={'lookout': profile}))


@pytest.mark.parametrize('profile,finish', list(product(PROFILES, VARIANTS)))
def test_independent_lookout_and_finish(profile, finish):
    doc = build(profile, finish)
    counts = Counter(p.role for p in doc.placements)
    assert counts['shutter'] == (6*counts['balustrade'] if profile == PROFILES[1] else 0)
    assert next(p for p in doc.placements if p.role == 'roof').material == (
        (56, 96, 77, 255) if finish == VARIANTS[0] else (121, 63, 52, 255))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']


def test_growth_and_fixed_openings():
    counts = []
    for size in ((5.,12.,5.), (10.,24.,11.)):
        doc = build(PROFILES[1], VARIANTS[0], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size, abs=2e-6)
        _, z, _, _ = Diaolou(doc.request).layout()
        walls = [p for p in doc.placements if p.role == 'wall']

        def occupied(x, y):
            return any(all(abs(v-c) < d/2-1e-6 for v,c,d in zip((x,y,-z+.13),p.position,p.dimensions))
                       for p in walls)

        assert not any(occupied(x, 2.35) for x in (-.55,0.,.55))
        assert all(occupied(x, 2.35) for x in (-.57,.57))
        assert occupied(0.,2.37)
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][role] > counts[0][role] for role in ('wall','floor','pier','roof','rafter'))


def test_seed_and_incomplete_shutter():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    request.parameters['lookout'] = PROFILES[1]
    doc = author_document(request)
    assert doc.placements == author_document(request).placements
    doc.placements.remove(next(p for p in doc.placements if p.role == 'shutter'))
    assert not next(c for c in rule_checks(doc, None) if c[0] == 'lookout_bays')[1]
