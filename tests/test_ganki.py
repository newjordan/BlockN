from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.ganki import Gangi, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_gangi_envelope_and_walk(profile, variant, w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, seed=19, parameters={'walk': profile}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert all(check[1] for check in rule_checks(doc, None))
    tiles = [p for p in doc.placements if p.role == 'tile' and p.parameters['roof_id'] == 'walk']
    assert tiles
    assert max(p.position[1] for p in tiles if p.position[0] < w/2-1) > max(
        p.position[1] for p in tiles if p.position[0] > w/2-.15)


def test_growth_and_walk_audit():
    req = BuildRequest(product=PRODUCT, depth=9, parameters={'walk': PROFILES[0]})
    model = Gangi(req)
    assert len(Gangi(replace(req, depth=20)).layout()[-1]) > len(model.layout()[-1])
    deep = Gangi(replace(req, parameters={'walk': PROFILES[1]}))
    assert deep.layout()[4] < model.layout()[4]
    rolled = roll_request(PRODUCT, 93)
    doc = author_document(rolled)
    assert doc.fingerprint() == author_document(rolled).fingerprint()
    post = next(p for p in doc.placements if p.role == 'post')
    missing = replace(doc, placements=[p for p in doc.placements if p.id != post.id])
    assert [c[0] for c in rule_checks(missing, None) if not c[1]] == ['gangi_bents']
    moved = replace(post, position=(post.position[0]-.45, *post.position[1:]))
    blocked = replace(doc, placements=[moved if p.id == post.id else p for p in doc.placements])
    assert [c[0] for c in rule_checks(blocked, None) if not c[1]] == ['gangi_through_walk']
