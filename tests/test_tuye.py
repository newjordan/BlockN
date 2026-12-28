from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document
from core.architecture.tuye import PRODUCT, PROFILES, SIZE, VARIANTS, Tuye, rule_checks


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_tuye_envelope_and_open_hood(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=42,
                       variant=variant, parameters={'throat': profile})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=1e-6)
    assert hi == pytest.approx((w/2, h, d/2))
    assert not oversized(doc.placements)
    assert all(c[1] for c in rule_checks(doc, None))
    assert sum(p.role == 'smoke_post' for p in doc.placements) == 4
    throat = .34 if profile == PROFILES[0] else .52
    for side in ('x-1', 'x+1', 'z-1', 'z+1'):
        boards = [p for p in doc.placements if p.role == 'smoke_board'
                  and p.parameters['hood_side'] == side]
        top = [p for p in boards if p.position[1]+p.dimensions[1]/2 == pytest.approx(h)]
        normal = 2 if side.startswith('x') else 0
        tip_vertices = [p.position[normal]+p.dimensions[normal]*v[normal] for p in top
                        for v in p.parameters['vertices']
                        if p.position[1]+p.dimensions[1]*v[1] == pytest.approx(h)]
        assert tip_vertices
        assert all(abs(v) == pytest.approx(throat) for v in tip_vertices)


def test_growth_randomness_and_blocked_throat():
    req = BuildRequest(product=PRODUCT, seed=42)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert Tuye(req).layout() != Tuye(replace(req, seed=43)).layout()
    grown = author_document(replace(req, depth=16))
    assert sum(p.role == 'rafter' for p in grown.placements) > sum(p.role == 'rafter' for p in doc.placements)
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 9)), None))
    missing = [p for p in doc.placements if p.parameters.get('hood_side') != 'x-1']
    assert not next(rule_checks(replace(doc, placements=missing), None))[1]
    hearth = next(p for p in doc.placements if p.role == 'hearth')
    cap = replace(hearth, id='test.cap', position=(0., 8.6, 0.))
    damaged = replace(doc, placements=[*doc.placements, cap])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['open_smoke_throat']
