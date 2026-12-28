from collections import Counter

import numpy as np
import pytest

from core.architecture import BuildRequest, describe_product
from core.architecture.flavian import PRODUCT, Arena, passages, rule_checks


def test_radial_barrels_and_aisles():
    assert describe_product(PRODUCT)['architect_id'] == 'flavian'
    c = Arena(BuildRequest(product=PRODUCT, detail='concept'))
    doc = c.compose()
    assert len(doc.placements) > 10000
    keys = [p for p in doc.placements if p.role == 'key']
    assert Counter((p.parameters['bay'], p.parameters['row']) for p in keys) == {
        (bay, row): 1 if row >= 0 else 3 for bay in range(32) for row in range(-2,16)}
    stairs = [p for p in doc.placements if p.role == 'tread']
    assert {p.parameters['bay'] for p in stairs} == set(range(2,32,4))
    # The lower flights include supporting lifts beneath each walking surface.
    for bay in range(2,32,4):
        tops = {}
        for p in stairs:
            if p.parameters['bay'] == bay:
                step = p.parameters['step']
                tops[step] = max(tops.get(step, 0), p.position[1]+p.dimensions[1]/2)
        assert tops == pytest.approx({i: .18*(i+1) for i in range(52)})
    for p in [keys[5], keys[-1], stairs[40]]:
        doc.placements.remove(p)
    check = next(rule_checks(doc,c.form))
    assert not check[1] and set(check[-1]) == {keys[5].id, keys[-1].id, stairs[40].id}


def test_tunnel_obstruction():
    c = Arena(BuildRequest(product=PRODUCT))
    obstruction = np.array([[[30,0,-1],[30,0,1],[30,2,0]]])
    assert not passages(c, obstruction)
    assert passages(c, obstruction+[0,3,0])
