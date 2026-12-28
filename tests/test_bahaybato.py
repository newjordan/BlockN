from collections import Counter
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.bahaybato import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('vents,variant', list(product(PROFILES, VARIANTS)))
def test_quality_and_independent_controls(vents, variant):
    result = build(BuildRequest(product=PRODUCT, seed=41, variant=variant, parameters={'vents': vents}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    counts = Counter(p.role for p in result.document.placements)
    assert counts['shell'] > counts['post']
    assert bool(counts['shutter']) == (vents == PROFILES[1])


def test_envelope_growth_and_catalog():
    assert describe_product(PRODUCT)['architect_id'] == 'bahaybato'
    assert roll_request(PRODUCT, 49) == roll_request(PRODUCT, 49)
    counts = []
    for w, h, d in zip(*SIZE.values()):
        request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=49)
        doc = author_document(request)
        low, high = extent(doc.placements)
        assert low == pytest.approx((-w/2, 0, -d/2))
        assert high == pytest.approx((w/2, h, d/2))
        assert all(check[1] for check in rule_checks(doc, None))
        counts.append(Counter(p.role for p in doc.placements))
    assert counts[1]['shell'] > counts[0]['shell']
    assert counts[1]['rafter'] > counts[0]['rafter']
