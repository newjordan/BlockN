from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.connectedfarm import PRODUCT, PROFILES, SIZE, VARIANTS, ConnectedFarm, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


@pytest.mark.parametrize('plan,finish', list(product(PROFILES, VARIANTS)))
@pytest.mark.parametrize('width,height,depth', [tuple(v[i] for v in SIZE.values()) for i in (0, 1)])
def test_four_linked_wings(plan, finish, width, height, depth):
    req = BuildRequest(product=PRODUCT, seed=41, width=width, height=height, depth=depth,
                       variant=finish, parameters={'range_plan': plan})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2, 0, -depth/2))
    assert hi == pytest.approx((width/2, height, depth/2))
    wings = list(ConnectedFarm(req).layout())
    assert [w.name for w in wings] == ['big-house', 'little-house', 'back-house', 'barn']
    for a, b in zip(wings, wings[1:]):
        assert a.front == pytest.approx(b.back)
    if plan == 'flush-dooryard':
        assert [w.x-w.half for w in wings] == pytest.approx([wings[-1].x-wings[-1].half]*4)
    else:
        assert all(w.x == 0 for w in wings)
    assert all(c[1] for c in rule_checks(doc, None))


def test_growth_and_obstructed_connection():
    req = roll_request(PRODUCT, 19)
    assert req == roll_request(PRODUCT, 19)
    shallow, deep = [author_document(replace(req, depth=d)) for d in SIZE['depth']]
    def bays(doc):
        return doc.metadata['connectedfarm_rules']['window_bays']
    assert all(bays(deep)[key] > count for key, count in bays(shallow).items())
    front = next(p for p in shallow.placements if p.role == 'plinth' and
                 p.parameters['wing'] == 'big-house' and p.parameters['face'] == 'front')
    obstruction = replace(front, position=(0, *front.position[1:]))
    damaged = replace(shallow, placements=[*shallow.placements, obstruction])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['connected_passage']
