"""Civic plans, recutting limits, and damage to actual joints rather than metadata."""
from copy import deepcopy
from itertools import pairwise

import pytest

from core.architecture import raincity, rainrace, rainwright
from core.architecture.castleworks import vertices
from core.architecture.construction import construction_report
from core.architecture.historic import historic_checks
from core.architecture.masonry import ashlar_checks
from core.architecture.service import author_document


def faults(doc):
    form = rainwright.FORMS[doc.request.product]
    return {name: ids for name, ok, _, _, ids in rainwright.rule_checks(doc, form) if not ok}


@pytest.mark.parametrize('product, damage', [
    (raincity.TEMPLE, [('lotus', 'lotus_beds'), ('corolla', 'lotus_beds')]),
    (raincity.CASTLE, [('wall_walk', 'curtain_caps'), ('hall joist', 'hall_bearings')]),
    (raincity.CATHEDRAL, [('rib', 'vault_ribs'), ('choir', 'vault_ribs')]),
    (raincity.VILLAGE, [('threshold', 'village_doors'), ('loft_step', 'village_doors')]),
])
def test_civic_joints_without_setout(product, damage):
    d = author_document(dict(product=product, detail='concept', seed=41))
    d.metadata.clear()
    assert not [c.code for c in historic_checks(d) + ashlar_checks(d) if c.status == 'fail']
    for role, code in damage:
        part = next(p for p in d.placements if p.role == role or p.parameters.get('construction') == role)
        x, y, z = part.position
        part.position = (x, y + .11, z)
        assert code in faults(d)
        part.position = (x, y, z)


@pytest.mark.parametrize('width, grade, spans', [(62, 3, 5), (104, 10, 9)])
def test_river_gains_complete_orders_and_stays_on_grade(width, grade, spans):
    d = author_document(dict(product=rainrace.PRODUCT, width=width, seed=30, detail='concept',
                             parameters={'grade': grade}))
    parts = d.placements
    assert len([p for p in parts if p.role == 'key']) == 2 * (spans + 2 * spans)
    assert len([p for p in parts if p.role == 'spout']) == spans
    measured = construction_report(d)['headrace']
    d.metadata.clear()
    assert not [c.code for c in historic_checks(d) + ashlar_checks(d) if c.status == 'fail']
    beds = sorted((vertices(p) for p in parts if p.role == 'current'), key=lambda q: q[4][0])
    for a, b in pairwise(beds):
        assert a[7] == pytest.approx(b[4], abs=1e-6)
        assert a[6] == pytest.approx(b[5], abs=1e-6)
    for q in beds:
        assert (q[4][1] - q[7][1]) * 1000 == pytest.approx(grade * (q[7][0] - q[4][0]), abs=1e-5)
    assert measured['fall_m'] == pytest.approx((beds[0][4][1] - beds[-1][7][1]), abs=1e-6)
    if width == 62:
        for role, code in [('bank', 'headrace'), ('current', 'headrace'), ('cascade', 'drop_eyes'),
                           ('key', 'stone_joints'), ('spring block', 'springings')]:
            p = next(p for p in parts if p.role == role or p.parameters.get('construction') == role)
            x, y, z = p.position
            p.position = (x, y + .09, z)
            assert code in faults(d)
            p.position = (x, y, z)
        plug = deepcopy(next(p for p in parts if p.role == 'stop'))
        plug.id, plug.role = 'fallen_block', 'paving'
        x, y, _ = beds[len(beds) // 2][4]
        plug.position, plug.dimensions = (x, y + .07, 0.), (.25, .14, .25)
        parts.append(plug)
        assert plug.id in faults(d)['headrace']


def test_race_rejects_bad_grade():
    for grade in (0., -2., True, 10.1):
        with pytest.raises(ValueError, match='grade'):
            author_document(dict(product=rainrace.PRODUCT, parameters={'grade': grade}))
