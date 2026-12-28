from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.service import author_document
from core.architecture.historic import extent, roll_request
from core.architecture.hjell import PRODUCT, PROFILES, SIZE, VARIANTS, Hjell, rule_checks


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_rack_extents_and_bay_rules(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                       seed=71, parameters={'rails': profile})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    _, _, _, bents, rows = Hjell(req).layout()
    assert len(bents) >= 3
    assert all(b-a <= 2.4*1.12 for a,b in zip(bents, bents[1:]))
    assert len([p for p in doc.placements if p.role == 'rail']) == 2*(len(bents)-1)*len(rows)
    for side in (-1, 1):
        for j in range(len(rows)):
            rails = sorted((p for p in doc.placements if p.role == 'rail'
                            and p.parameters['side'] == side and p.parameters['row'] == j),
                           key=lambda p: p.position[2])
            for a,b in zip(rails, rails[1:]):
                assert a.position[2]+a.dimensions[2]/2 == pytest.approx(b.position[2]-b.dimensions[2]/2)
    assert all(c[1] for c in rule_checks(doc, None))


def test_growth_profiles_randomization_and_damage():
    req = BuildRequest(product=PRODUCT, width=4., height=4.8, depth=13., seed=71,
                       parameters={'rails': PROFILES[0]})
    doc = author_document(req)
    assert author_document(req).fingerprint() == doc.fingerprint()
    assert len(Hjell(replace(req, depth=20.)).layout()[3]) > len(Hjell(req).layout()[3])
    assert len(Hjell(replace(req, parameters={'rails': PROFILES[1]})).layout()[4]) > len(Hjell(req).layout()[4])
    assert len({len(Hjell(replace(req, seed=s)).layout()[3]) for s in range(20)}) > 1
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 19)), None))
    for role, code in [('rail', 'continuous_drying_rails'), ('brace', 'complete_braced_bents')]:
        index = next(i for i,p in enumerate(doc.placements) if p.role == role)
        damaged = replace(doc, placements=doc.placements[:index]+doc.placements[index+1:])
        assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == [code]
