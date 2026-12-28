from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.adobemission import CRESTS, PRODUCT, VARIANTS, Mission, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('crest,variant', list(product(CRESTS, VARIANTS)))
@pytest.mark.parametrize('w,h,d', [(6., 6.8, 11.), (10., 9.5, 22.)])
def test_bonded_shell_and_crest(crest, variant, w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, parameters={'crest': crest}, seed=41))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(check[1] for check in rule_checks(doc, None))
    lintel, = [p for p in doc.placements if p.parameters.get('opening') == 'entry']
    assert lintel.dimensions[0] == pytest.approx(1.70)
    assert lintel.position[1]-lintel.dimensions[1]/2 == pytest.approx(2.40)
    assert len({p.parameters['opening_id'] for p in doc.placements if p.role == 'arch'}) == 1+CRESTS.index(crest)


def test_growth_seed_and_missing_bell():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    assert Mission(req).layout() != Mission(replace(req, seed=42)).layout()
    short, long = (author_document(replace(req, depth=d)) for d in (11., 22.))
    for role in ('viga', 'buttress', 'glass'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in short.placements)
    bell = next(p for p in short.placements if p.role == 'bell')
    broken = replace(short, placements=[p for p in short.placements if p.id != bell.id])
    assert [check[0] for check in rule_checks(broken, None) if not check[1]] == ['bell_lights']
