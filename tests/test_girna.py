from dataclasses import replace
from itertools import product
from math import sin

import pytest

from core.architecture import BuildRequest
from core.architecture.girna import ENTRY, PRODUCT, PROFILES, SIZE, VARIANTS, Girna, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_dry_stone_seating_and_open_entry(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, variant=variant,
                       seed=42, parameters={'shoulder': profile})
    doc = author_document(req)
    hut = Girna(req)
    low, high = extent(doc.placements)
    assert low[1] == pytest.approx(0)
    assert high[1] == pytest.approx(h)
    assert high[0]-low[0] == pytest.approx(w, abs=.01)
    assert d-.4 < high[2]-low[2] <= d+1e-8
    roof = [c for c in hut.courses() if c[0] == 'corbel']
    for a,b in zip(roof, roof[1:]):
        assert a[3] == pytest.approx(b[2])
        assert 0 < a[5]-b[5] <= .125+1e-8
        assert b[5]-a[4] >= .30
    lintel, = [s for s in hut.stone_layout() if s[0] == 'lintel']
    assert lintel[3] == pytest.approx(ENTRY)
    assert 2*lintel[5]*sin((lintel[-1]-lintel[-2])/2)*w/max(w,d) == pytest.approx(.80)
    assert all(check[1] for check in rule_checks(doc, None))


def test_seed_profiles_growth_and_missing_closure():
    req = BuildRequest(product=PRODUCT, width=4.8, height=3.25, depth=4.8, seed=42)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert Girna(req).layout() != Girna(replace(req, seed=17)).layout()
    assert Girna(req).layout()[1] < Girna(replace(req, parameters={'shoulder': PROFILES[1]})).layout()[1]
    assert Girna(req).layout()[-1] < Girna(replace(req, width=6, depth=6)).layout()[-1]
    damaged = replace(doc, placements=tuple(p for p in doc.placements if p.role != 'closure'))
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['complete_corbelled_chamber']
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 19)), None))
