from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.clapper import PRODUCT, PROFILES, SIZE, VARIANTS, Clapper, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_clappers_share_bearing_stones_without_filling_water_bays(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                       variant=variant, parameters={'pier_plan': profile})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    slabs = [p for p in doc.placements if p.role == 'clapper']
    caps = [p for p in doc.placements if p.role == 'bearing']
    piers = [p for p in doc.placements if p.role == 'pier']
    assert len(caps) == len(slabs)+1
    assert all(p.dimensions[1] <= .31+1e-8 for p in piers)
    assert all(len(p.parameters['vertices']) == (12 if profile == PROFILES[1] and
               0 < p.parameters['seat'] < len(caps)-1 else 8) for p in piers)
    for slab, a, b in zip(slabs, caps, caps[1:]):
        y, z = slab.position[1:]
        thick, length = slab.dimensions[1:]
        assert .8 < length <= 3.1*1.09
        assert a.position[2]+a.dimensions[2]/2 == pytest.approx(z-length/2+.40)
        assert b.position[2]-b.dimensions[2]/2 == pytest.approx(z+length/2-.40)
        for cap in (a, b):
            assert cap.position[1]+cap.dimensions[1]/2 == pytest.approx(y-thick/2)
    assert all(check[1] for check in rule_checks(doc, None))


def test_reroll_growth_and_missing_stones():
    req = roll_request(PRODUCT, 71)
    doc = author_document(req)
    assert roll_request(PRODUCT, 71) == req
    assert author_document(req).fingerprint() == doc.fingerprint()
    assert len(Clapper(replace(req, depth=18)).layout()[-1]) > len(Clapper(replace(req, depth=5)).layout()[-1])
    assert len({roll_request(PRODUCT, seed).width for seed in range(10)}) > 1
    for role, rule in [('clapper', 'continuous_slab_crossing'), ('bearing', 'complete_dry_stone_seats')]:
        removed = next(p for p in doc.placements if p.role == role)
        damaged = replace(doc, placements=[p for p in doc.placements if p.id != removed.id])
        assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == [rule]
