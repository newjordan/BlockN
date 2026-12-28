from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.palloza import HEAD, Palloza, PRODUCT, PROFILES, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('eaves,finish', list(product(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', [(6., 4.6, 13.), (10., 7.5, 22.)])
def test_capsule_envelopes(eaves, finish, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                       seed=19, parameters={'eaves': eaves}, variant=finish)
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0., -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    lintel, = (p for p in doc.placements if p.role == 'lintel')
    assert lintel.dimensions[2] == pytest.approx(1.46)
    assert lintel.position[1] - lintel.dimensions[1]/2 == pytest.approx(HEAD)
    assert all(c[1] for c in rule_checks(doc, None))
    assert not oversized(doc.placements)


def test_growth_seed_and_missing_hip():
    req = roll_request(PRODUCT, 91)
    assert req == roll_request(PRODUCT, 91)
    assert Palloza(req).layout()[2] != Palloza(replace(req, seed=92)).layout()[2]
    short, long = (author_document(replace(req, depth=d)) for d in (13., 22.))
    for role in ('wall', 'thatch', 'rafter'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in short.placements)
    damaged = replace(short, placements=[p for p in short.placements if not (
        p.role == 'thatch' and p.parameters['face'] == 2)])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['complete_thatch_hip']


def test_rejects_shallow_thatch_envelope():
    req = BuildRequest(product=PRODUCT, width=10., height=4.6, depth=16.)
    with pytest.raises(ValueError, match='height/width'):
        author_document(req)
