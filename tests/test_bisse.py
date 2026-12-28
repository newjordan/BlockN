from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.bisse import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


def parts(doc, role):
    return [p for p in doc.placements if p.role == role]


def vertices(p):
    return [tuple(a*b+c for a, b, c in zip(v, p.dimensions, p.position)) for v in p.parameters['vertices']]


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_open_channel_on_trestles(profile, variant, w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=71,
                                       parameters={'bracing': profile}, variant=variant))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    floors = parts(doc, 'invert')
    caps = parts(doc, 'cap')
    assert len(caps) == len(floors)+1
    assert len(parts(doc, 'transverse')) == 2*len(caps)
    ends = []
    for floor in floors:
        points = vertices(floor)
        a, b = min(v[2] for v in points), max(v[2] for v in points)
        assert 0 < b-a <= 2.6*1.12+.48
        upstream = max(y for _, y, z in points if z == a)
        downstream = max(y for _, y, z in points if z == b)
        assert .009 <= (upstream-downstream)/(b-a) <= .015
        ends.append(((a, upstream), (b, downstream)))
        cheeks = [p for p in parts(doc, 'cheek') if p.parameters['bay'] == floor.parameters['bay']]
        assert len(cheeks) == 2
        for cheek in cheeks:
            x, _, z = cheek.position
            assert abs(x)-cheek.dimensions[0]/2 == pytest.approx(w*.24)
            assert z == pytest.approx((a+b)/2)
    for i, (left, right) in enumerate(zip(ends, ends[1:]), start=1):
        assert left[1] == pytest.approx(right[0])
        assert caps[i].position[2] == pytest.approx(left[1][0])
    assert all(check[1] for check in rule_checks(doc, None))


def test_seed_span_growth_and_damage():
    req = roll_request(PRODUCT, 71)
    doc = author_document(req)
    assert req == roll_request(PRODUCT, 71)
    assert doc.fingerprint() == author_document(req).fingerprint()
    small, large = [author_document(replace(req, depth=d)) for d in SIZE['depth']]
    assert len(parts(small, 'cap')) < len(parts(large, 'cap'))
    for role, code in [('invert', 'continuous_downhill_channel'), ('cap', 'complete_trestles')]:
        missing = parts(doc, role)[0]
        damaged = replace(doc, placements=[p for p in doc.placements if p != missing])
        assert [check[0] for check in rule_checks(damaged, None) if not check[1]] == [code]
