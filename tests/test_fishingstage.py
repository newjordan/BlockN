from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.fishingstage import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent
from core.architecture.service import author_document


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('landing,variant', tuple(product(PROFILES, VARIANTS)))
def test_envelope_and_landing(width, height, depth, landing, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                       seed=55, variant=variant, parameters={'landing': landing}))
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2,0,-depth/2))
    assert high == pytest.approx((width/2,height,depth/2))
    assert all(ok for _,ok,*_ in rule_checks(doc,None))


def test_depth_adds_bents_without_stretching_entry_or_landing():
    request = BuildRequest(product=PRODUCT, seed=55, parameters={'landing': PROFILES[1]})
    short,long = [author_document(replace(request, depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    assert sum(p.role=='pile' for p in short.placements) < sum(p.role=='pile' for p in long.placements)
    def lintel(doc):
        return next(p.dimensions for p in doc.placements if p.role == 'lintel')
    assert lintel(short) == pytest.approx(lintel(long))
    for doc in (short,long):
        fenders = [p for p in doc.placements if p.role=='fender']
        assert [p.position[0] for p in fenders] == pytest.approx([-.875,.875])
    broken = replace(long, placements=[p for p in long.placements if p.role!='pile'])
    assert not dict((code,ok) for code,ok,*_ in rule_checks(broken,None))['pile_bents']
