import numpy as np

import pytest

from core.architecture import BuildRequest, describe_product
from core.architecture.citadel_bridge import Bridge, PRODUCT, GRADE, clear, rule_checks


def test_twin_leats():
    assert describe_product(PRODUCT)['architect_id'] == 'citadelbridge'
    c = Bridge(BuildRequest(product=PRODUCT, detail='concept'))
    d = c.compose()
    assert len(d.placements) > 10000
    for side in (-1, 1):
        bed = sorted((p for p in d.placements if p.role == 'invert' and p.position[0]*side>0),
                     key=lambda p: p.position[2])
        assert len(bed) == 120
        assert sum(p.dimensions[2] for p in bed) == pytest.approx(c.d)
        # The bearing bed is level; only the upper face falls.
        for p in bed:
            vertices = np.array(p.parameters['vertices'])*p.dimensions+p.position
            for z in (vertices[:,2].min(), vertices[:,2].max()):
                head = vertices[vertices[:,2] == z,1].max()
                assert head == pytest.approx(24.55-GRADE*(z+c.d/2))
        for p,q in zip(bed, bed[1:]):
            assert q.position[2]-p.position[2] == pytest.approx((p.dimensions[2]+q.dimensions[2])/2)
    assert all(ok for _, ok, *_ in rule_checks(d, c.form))
    boxes = [(np.subtract(p.position, np.array(p.dimensions)/2),
              np.add(p.position, np.array(p.dimensions)/2)) for p in d.placements]
    for x,y in [(0,18), (-4,25), (4,25)]:
        assert not clear(c, boxes+[[[x-.1,y,-36],[x+.1,y+.1,-35]]])
    for spring in set(p.parameters['spring'] for p in d.placements if p.role=='key'):
        d.placements.remove(next(p for p in d.placements if p.role=='key' and p.parameters['spring']==spring))
    d.placements.remove(bed[50])
    assert len(next(rule_checks(d,c.form))[-1]) == 4


def test_castellum():
    c = Bridge(BuildRequest(product=PRODUCT, variant='castellum', detail='concept'))
    d = c.compose()
    boxes = np.array([(np.subtract(p.position, np.array(p.dimensions)/2),
                       np.add(p.position, np.array(p.dimensions)/2)) for p in d.placements])
    assert clear(c, boxes)
    rises = {}
    for p,b in zip(d.placements, boxes):
        if p.role == 'tread':
            i = int((p.position[2]-c.d/2-1)/.4)
            rises[i] = max(rises.get(i, 0), b[1,1])
    assert [rises[i] for i in range(40)] == pytest.approx(np.arange(16.2,24.1,.2))
    for x,y,z in [(0,20,7), (-4,25,.5), (4,23.6,9), (-5.5,23.5,22), (3.5,23.5,23)]:
        obstruction = np.array([x,y,c.d/2+z])+np.array([[-.1],[.1]])
        assert not clear(c, np.vstack((boxes, [obstruction])))
    for role in ('weir','tread','key'):
        d.placements.remove(next(p for p in d.placements if p.role==role and p.position[2]>c.d/2))
    assert len(next(rule_checks(d,c.form))[-1]) == 3


def test_cataracts():
    c = Bridge(BuildRequest(product=PRODUCT, variant='watermill', detail='concept'))
    d = c.compose()
    z = c.d/2+24
    boxes = np.array([np.array(p.position)+np.array([[-.5],[.5]])*p.dimensions
                      for p in d.placements])
    assert clear(c, boxes)
    for sign in (-1, 1):
        steps = {}
        for p,b in zip(d.placements, boxes):
            if p.role == 'cascade' and p.position[0]*sign > 0:
                i = int(p.position[2]-z)
                steps[i] = max(steps.get(i,0), b[1,1])
        assert [steps[i] for i in range(10)] == pytest.approx(np.arange(22.5,17.9,-.5))
        assert sum(p.role == 'scoop' and p.position[0]*sign > 0 for p in d.placements) == 32
    for x,y,t in [(0,25,-.5),(0,24,3),(4,23,16),(-5,20.5,5.5),(4,18.4,12),
                  (-4,6.4,16),(5,12,22)]:
        obstruction = np.array([x,y,z+t])+np.array([[-.1],[.1]])
        assert not clear(c, np.vstack((boxes, [obstruction])))
    for role in ('cascade','key','scoop','tread','axle'):
        d.placements.remove(next(p for p in d.placements if p.role==role and p.position[2]>z))
    assert len(next(rule_checks(d,c.form))[-1]) == 5


def test_distribution():
    c = Bridge(BuildRequest(product=PRODUCT, variant='distribution', detail='concept'))
    d = c.compose()
    z = c.d/2+24
    boxes = np.array([np.array(p.position)+np.array([[-.5],[.5]])*p.dimensions
                      for p in d.placements])
    assert clear(c, boxes)
    for x in (-4,4):
        stairs = sorted(b[1,1] for p,b in zip(d.placements,boxes)
                        if p.role=='tread' and p.position[0]==x)
        assert stairs == pytest.approx(np.arange(24.2,26.1,.2))
    for x in (-8,0,8):
        leaves = sorted({b[0,1] for p,b in zip(d.placements,boxes)
                        if p.role=="leaf" and abs(p.position[0]-x)<2})
        assert leaves == pytest.approx(23+.35*np.arange(6))
        for t,y in [(20,22.5),(20,27),(14,6)]:
            block = np.array([x,y,z+t])+np.array([[-.1],[.1]])
            assert not clear(c,np.vstack((boxes,[block])))
    for x,y,t in [(-4,26,5),(4,27,14),(0,25,1),(3.5,23.3,1),(0,22.5,6)]:
        block = np.array([x,y,z+t])+np.array([[-.1],[.1]])
        assert not clear(c,np.vstack((boxes,[block])))
    for role in ('leaf','guide','lift','tread','stringer','key','invert'):
        d.placements.remove(next(p for p in d.placements if p.role==role and p.position[2]>z))
    assert len(next(rule_checks(d,c.form))[-1]) == 7


def test_saddle():
    c = Bridge(BuildRequest(product=PRODUCT, variant='siphon', detail='concept'))
    d = c.compose()
    boxes = np.array([np.array(p.position)+np.array([[-.5],[.5]])*p.dimensions
                      for p in d.placements])
    assert clear(c,boxes)
    z = c.d/2
    for sign in (-1,1):
        x = sign*(3+c.w/2)/2
        for t,y in [(15,24.8),(18,12),(32,8.5),(78,18),(81,24)]:
            block = np.array([x,y,z+t])+np.array([[-.1],[.1]])
            assert not clear(c,np.vstack((boxes,[block])))
    for x,t,y in [(-1,8,19),(1,8,15),(1,48,11),(-1,74,25),(1,94,17)]:
        block = np.array([x,y,z+t])+np.array([[-.1],[.1]])
        assert not clear(c,np.vstack((boxes,[block])))
    for end in (0,96):
        tops = {}
        for p,b in zip(d.placements,boxes):
            t = abs(p.position[2]-z-end)
            if p.role=='tread' and t<24:
                k = (p.position[0]>0, int(t/.4))
                tops[k] = max(tops.get(k,0),b[1,1])
        assert sorted(tops.values()) == pytest.approx([10+.2*i for i in range(1,71) if i!=30])
    for role in ('seal','liner','key','tread','leaf','axle','guide','invert'):
        d.placements.remove(next(p for p in d.placements if p.role==role and p.position[2]>z))
    assert len(next(rule_checks(d,c.form))[-1]) == 8
