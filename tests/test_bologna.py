from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.bologna import Bologna, FLOOR, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
def test_portico_envelope_and_arches(profile, variant, width, height, depth):
    req = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                       seed=42, variant=variant, parameters={'arch': profile})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2, 0, -depth/2))
    assert hi == pytest.approx((width/2, height, depth/2))
    _, stations, half, rise, spring, _ = Bologna(req).layout()
    assert rise/half == pytest.approx(1 if profile == PROFILES[0] else .59)
    assert spring + rise - FLOOR > 2.4
    assert len([p for p in doc.placements if p.role == 'plinth']) == len(stations)
    assert all(check[1] for check in rule_checks(doc, None))


def test_bay_growth_seed_and_damage():
    req = BuildRequest(product=PRODUCT, seed=42)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert len(Bologna(replace(req, depth=21)).layout()[1]) > len(Bologna(req).layout()[1])
    assert len({len(Bologna(replace(req, depth=13.3, seed=s)).layout()[1]) for s in range(12)}) > 1
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 63)), None))
    key = next(p for p in doc.placements if p.parameters.get('keystone'))
    obstacle = replace(key, id='obstacle', parameters={}, position=(0, 1, 0), dimensions=(.4, 1., .4))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != key.id]+[obstacle])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['bay_keystones', 'covered_public_walk']
