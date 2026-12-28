from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document
from core.architecture.zaanse import PRODUCT, SIZE, PROFILES, VARIANTS, rule_checks


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('verge,variant', tuple(zip(PROFILES, reversed(VARIANTS))))
def test_envelope(width, height, depth, verge, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                       seed=51, variant=variant, parameters={'verge': verge}))
    low, high = extent(doc.placements)
    assert high-low == pytest.approx((width, height, depth))
    assert all(result[1] for result in rule_checks(doc, None))
    assert {p.parameters['scalloped'] for p in doc.placements if p.role == 'verge'} == {verge == PROFILES[1]}


def test_depth_repeats_frames_and_removal_is_detected():
    request = roll_request(PRODUCT, 51)
    short, long = [author_document(replace(request, depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    ties = lambda doc: [p for p in doc.placements if p.role == 'tie']
    assert len(ties(long)) > len(ties(short))
    broken = replace(short, placements=[p for p in short.placements if p != ties(short)[0]])
    assert not dict((code, passed) for code, passed, *_ in rule_checks(broken, None))['zaanse_tie_frames']
