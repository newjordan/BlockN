from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.service import author_document
from core.architecture.wealden import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('profile,variant', list(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope_and_member_rules(w, h, d, profile, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, seed=19, parameters={'recess': profile}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert not [(c.code, c.primitive_ids[:4]) for c in historic_checks(doc) if c.status == 'fail']


def test_seed_growth_and_open_hall_audit():
    req = roll_request(PRODUCT, 93)
    assert author_document(req).fingerprint() == author_document(req).fingerprint()
    base = BuildRequest(product=PRODUCT, width=9, height=8, depth=6.5,
                        parameters={'recess': PROFILES[0]})
    small = author_document(base)
    bigger = author_document(replace(base, width=18))
    deep = author_document(replace(base, parameters={'recess': PROFILES[1]}))
    roles = lambda doc, role: [p for p in doc.placements if p.role == role]
    assert len(roles(bigger, 'knee')) > len(roles(small, 'knee'))
    assert len(roles(bigger, 'floor')) == len(roles(small, 'floor'))
    assert roles(deep, 'door')[0].position[2] - roles(small, 'door')[0].position[2] == pytest.approx(.24)
    assert roles(bigger, 'door')[0].dimensions[1] == roles(small, 'door')[0].dimensions[1]
    floor = roles(small, 'floor')[0]
    intruder = replace(floor, position=(0, *floor.position[1:]))
    damaged = replace(small, placements=[*small.placements, intruder])
    assert {check[0] for check in rule_checks(damaged, None) if not check[1]} == {
        'open_hall', 'jettied_chambers'}
    knee = roles(small, 'knee')[0]
    damaged = replace(small, placements=[p for p in small.placements if p is not knee])
    assert [check[0] for check in rule_checks(damaged, None) if not check[1]] == ['flying_wall_plate']
