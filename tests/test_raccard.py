from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.raccard import (CAP_TOP, DOOR_WIDTH, GALLERIES, PRODUCT,
                                        Raccard, SIZE, VARIANTS, rule_checks)
from core.architecture.service import author_document


@pytest.mark.parametrize('gallery,variant', tuple(product(GALLERIES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_envelope_and_supports(gallery, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                       seed=42, parameters={'gallery': gallery})
    doc = author_document(req)
    low, high = extent(doc.placements)
    assert low == pytest.approx((-w/2, 0, -d/2))
    assert high == pytest.approx((w/2, h, d/2))
    caps = [p for p in doc.placements if p.role == 'capstone']
    assert len(caps) == 2*(Raccard(req).layout()[4]+1)
    assert all(p.dimensions[0] > .60 and p.dimensions[2] > .60 for p in caps)
    assert all(p.position[1]+p.dimensions[1]/2 == pytest.approx(CAP_TOP) for p in caps)
    jambs = sorted((p for p in doc.placements if p.role == 'jamb'), key=lambda p:p.position[2])
    assert jambs[1].position[2]-jambs[0].position[2]-jambs[0].dimensions[2] == pytest.approx(DOOR_WIDTH)
    rail, = [p for p in doc.placements if p.role == 'rail']
    side = -1 if gallery == GALLERIES[0] else 1
    assert side*(rail.position[0]-jambs[0].position[0]) == pytest.approx(.88)
    assert all(c[1] for c in rule_checks(doc, None))


def test_seed_growth_and_support_loss():
    req = BuildRequest(product=PRODUCT, seed=42)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert Raccard(req).layout()[-1] != Raccard(replace(req, seed=17)).layout()[-1]
    assert Raccard(replace(req, depth=10)).layout()[4] > Raccard(replace(req, depth=5)).layout()[4]
    cap = next(p for p in doc.placements if p.role == 'capstone')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != cap.id])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['paired_mushroom_supports']
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 23)), None))
