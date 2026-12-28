from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.orkneycairn import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('cells,variant', tuple(product(PROFILES, VARIANTS)))
def test_cairn_envelope(width, height, depth, cells, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                       seed=56, variant=variant, parameters={'cells': cells}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2, 0, -depth/2))
    assert high == pytest.approx((width/2, height, depth/2))
    assert all(ok for _, ok, *_ in rule_checks(doc, None))


def test_passage_repeats_and_missing_crown_fails():
    request = BuildRequest(product=PRODUCT, seed=56)
    short, long = [author_document(replace(request, depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    caps = [[p for p in doc.placements if p.role == 'passage_cap' and 'bay' in p.parameters]
            for doc in (short, long)]
    assert len(caps[0]) < len(caps[1])
    assert all(p.dimensions[0] == pytest.approx(1.98) for group in caps for p in group)
    broken = replace(long, placements=[p for p in long.placements if p.role != 'crown'])
    assert not {code: ok for code, ok, *_ in rule_checks(broken, None)}['cairn_corbel_closure']
