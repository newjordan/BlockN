import numpy as np
import pytest

from core.architecture import BuildRequest, describe_product
from core.architecture.cliff_abbey import Abbey, PRODUCT, DECK, clear, rule_checks


def test_saint_orme():
    assert describe_product(PRODUCT)['architect_id'] == 'cliffabbey'
    c = Abbey(BuildRequest(product=PRODUCT,detail='concept'))
    d = c.compose()
    assert len(d.placements)>10000
    feet = [p for p in d.placements if p.role=='base']
    assert feet and all(p.position[1]-p.dimensions[1]/2 == pytest.approx(DECK) for p in feet)
    stairs = [p for p in d.placements if p.role=='tread' and p.position[0]>0]
    assert len(stairs)==112
    for i,p in enumerate(stairs):
        assert p.position[1]+p.dimensions[1]/2 == pytest.approx(.18*(i+1))
    boxes = [(np.subtract(p.position,np.array(p.dimensions)/2),
              np.add(p.position,np.array(p.dimensions)/2)) for p in d.placements]
    assert clear(c,boxes)
    for x,y,z in [(0,19,-6),(0,10,-26),(0,21,12),(-10,13,10)]:
        assert not clear(c,boxes+[[[x,y,z],[x+.2,y+.2,z+.1]]])
    damaged = [stairs[27], feet[2]] + [next(p for p in d.placements if p.role=='key' and
               p.parameters['spring']==y) for y in (21,DECK-2.42)]
    for p in damaged:
        d.placements.remove(p)
    check = next(rule_checks(d,c.form))
    assert not check[1] and set(check[-1])=={p.id for p in damaged}


def test_sea_range():
    from core.architecture.sea_cloister import accessible
    c = Abbey(BuildRequest(product=PRODUCT,detail='concept'))
    d = c.compose()
    steps = [p for p in d.placements if p.role=='sea_step']
    assert len(steps)==112
    for p,h in zip((steps[65],steps[-1]),(12,DECK)):
        assert p.position[1]+p.dimensions[1]/2 == pytest.approx(h)
    boxes = [(np.subtract(p.position,np.array(p.dimensions)/2),
              np.add(p.position,np.array(p.dimensions)/2)) for p in d.placements]
    assert accessible(boxes,DECK)
    for x,y,z in [(-30,8,-27),(-28,13,-17),(-25,13,8),(-22,21,17),(-13,21,7)]:
        assert not accessible(boxes+[[[x,y,z],[x+.1,y+.1,z+.1]]],DECK)
    damage = [steps[67]] + [next(p for p in d.placements if p.role=='key' and
              p.parameters['spring']==h) for h in (17.7,DECK+2.8,DECK+5)]
    for p in damage:
        d.placements.remove(p)
    assert set(next(rule_checks(d,c.form))[-1])=={p.id for p in damage}
