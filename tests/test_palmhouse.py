from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build
from core.architecture.historic import extent
from core.architecture.palmhouse import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('barrel,finish', tuple(product(PROFILES, VARIANTS)))
def test_bounds_and_rules(width, height, depth, barrel, finish):
    doc = author_document(BuildRequest(product=PRODUCT,width=width,height=height,depth=depth,
                                       variant=finish,seed=32,parameters={'barrel':barrel}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2,0,-depth/2))
    assert hi == pytest.approx((width/2,height,depth/2))
    assert all(ok for _,ok,*_ in rule_checks(doc,None))


def test_depth_repeats_and_roof_gap_is_detected():
    req = BuildRequest(product=PRODUCT,seed=17)
    short, long = [author_document(replace(req,depth=d)) for d in SIZE['depth']]
    assert short.fingerprint() == author_document(short.request).fingerprint()
    assert len(long.placements) > len(short.placements)
    pane = next(p for p in short.placements if p.role=='roof_light')
    broken = replace(short,placements=[p for p in short.placements if p.id!=pane.id])
    assert not dict((code,ok) for code,ok,*_ in rule_checks(broken,None))['palmhouse_roof_light_grid']


@pytest.mark.parametrize('barrel,finish', tuple(zip(PROFILES, VARIANTS)))
def test_maximum_size_passes_quality(barrel,finish):
    req = BuildRequest(product=PRODUCT,width=14,height=10,depth=28,seed=32,
                       variant=finish,parameters={'barrel':barrel})
    result = build(req)
    assert result.quality.status == 'pass', [c.message for c in result.quality.checks if c.status=='fail']
