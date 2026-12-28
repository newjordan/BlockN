from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request, style_for
from core.architecture.members import oversized
from core.architecture.wharenui import PORCHES, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


def request(size=(8., 5.8, 13.), porch=PORCHES[0], finish=VARIANTS[0]):
    w, h, d = size
    return BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=41,
                        variant=finish, parameters={'porch': porch})


@pytest.mark.parametrize('size', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('porch', PORCHES)
def test_envelope_and_entry(size, porch):
    w, h, d = size
    doc = build_document(request(size, porch))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0., -d/2), abs=1e-6)
    assert hi == pytest.approx((w/2, h, d/2), abs=1e-6)
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))


def test_styles_seed_growth_and_obstruction():
    assert style_for(PRODUCT) is not None
    req = request()
    doc = build_document(req)
    assert build_document(req).fingerprint() == doc.fingerprint()
    assert build_document(replace(req, seed=27)).fingerprint() != doc.fingerprint()
    assert roll_request(PRODUCT, 27).product == PRODUCT
    for porch, finish in product(PORCHES, VARIANTS):
        styled = build_document(request(porch=porch, finish=finish))
        rules = styled.metadata['wharenui_rules']
        assert rules['variant'] == finish
        assert rules['porch_depth'] == (1.85 if porch == PORCHES[0] else 2.65)
        assert rules['doorway'] == [1.04, 2.06]
    longer = build_document(replace(req, depth=18.))
    assert longer.metadata['wharenui_rules']['wall_bays'] > doc.metadata['wharenui_rules']['wall_bays']
    post = next(p for p in doc.placements if p.role == 'post')
    blocked = replace(doc, placements=[replace(p, position=(-.70, 1.5, -5.)) if p.id == post.id else p
                                      for p in doc.placements])
    assert list(rule_checks(blocked, None))[0][1] is False
