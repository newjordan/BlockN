from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.niashouse import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('entry,variant', tuple(product(PROFILES, VARIANTS)))
def test_envelope_and_rules(width, height, depth, entry, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=width, height=height,
                                       depth=depth, seed=51, variant=variant,
                                       parameters={'entry': entry}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2, 0, -depth/2))
    assert high == pytest.approx((width/2, height, depth/2))
    assert all(passed for _, passed, *_ in rule_checks(doc, None))
    steps = [p for p in doc.placements if p.role == 'stair' and 'step' in p.parameters]
    head, = [p for p in doc.placements if p.role == 'header']
    assert len(steps) == 7
    assert all(p.position[2] == pytest.approx(head.position[2]) for p in steps)
    assert all(p.position[0] * head.position[0] > 0 for p in steps)


def test_depth_repeats_braces_and_missing_member_is_detected():
    request = roll_request(PRODUCT, 51)
    short, long = [author_document(replace(request, depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    short_braces, long_braces = [[p for p in doc.placements if p.role == 'brace']
                                 for doc in (short, long)]
    assert len(long_braces) > len(short_braces)
    broken = replace(short, placements=[p for p in short.placements if p != short_braces[0]])
    assert not dict((code, passed) for code, passed, *_ in rule_checks(broken, None))['nias_opposed_braces']
