from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.bure import Bure, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_bure_hip_and_platform(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=42,
                       variant=variant, parameters={'platform': profile})
    doc = author_document(req)
    parts = doc.placements
    lo, hi = extent([p for p in parts if p.role == 'thatch'])
    assert (lo[0], lo[2], hi[0], hi[1], hi[2]) == pytest.approx((-w/2, -d/2, w/2, h, d/2))
    assert not oversized(parts)
    assert all(c[1] for c in rule_checks(doc, None))
    deck = .48 if profile == PROFILES[0] else .84
    steps = [p for p in parts if p.role == 'step']
    assert max(p.position[1]+p.dimensions[1]/2 for p in steps) == pytest.approx(deck)
    assert all(p.dimensions[2] == pytest.approx(.25) for p in steps)
    lintel, = (p for p in parts if p.role == 'lintel')
    assert lintel.position[1]-lintel.dimensions[1]/2 == pytest.approx(deck+1.86)


def test_bure_growth_seed_and_quality_failures():
    req = BuildRequest(product=PRODUCT, seed=42)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert Bure(req).layout() != Bure(replace(req, seed=43)).layout()
    grown = author_document(replace(req, depth=15))
    for role in ('post', 'yavu', 'thatch', 'rafter'):
        assert sum(p.role == role for p in grown.placements) > sum(p.role == role for p in doc.placements)
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 9)), None))
    missing = [p for p in doc.placements if not (p.role == 'thatch' and p.parameters['face'] == 'back')]
    assert not next(rule_checks(replace(doc, placements=missing), None))[1]
    cap = next(p for p in missing if p.role == 'lintel')
    blocked = replace(cap, id='test.blocker', position=(0, 1.3, cap.position[2]))
    damaged = replace(doc, placements=[*doc.placements, blocked])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['open_yavu_entry']
