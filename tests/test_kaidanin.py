from collections import Counter, defaultdict
from itertools import product
import numpy as np
import pytest
from core.architecture import kaidanin as k, timber_monuments


def stock(r,h):
    p = defaultdict(list)
    for role,m in k.splice(r,h):
        p[role].append(m)
    return p


def check(p,r,h):
    key, = p['drawkey']
    left,right = p['backing']
    low, = p['underlap']
    high, = p['overlap']
    assert key.bounds[0,1]<h-.36 and key.bounds[1,1]>h+.36
    for leaf,back,s in [(low,left,-1),(high,right,1)]:
        assert np.allclose(leaf.bounds[:,1],np.sort([h,h+s*.36]))
        assert np.allclose(back.bounds[:,1],np.sort([h,h-s*.36]))
        assert np.isclose(back.bounds[int(s<0),0],-leaf.bounds[int(s<0),0])
        for m in (leaf,back):
            for y,z in product(m.bounds[:,1],[-r-.32,-r+.32]):
                assert np.linalg.norm(m.vertices-[s*-z*k.SPLAY,y,z],axis=1).min()<1e-7
        for y in leaf.bounds[:,1]:
            for a,b in product((-1,1),repeat=2):
                edge = key.vertices[(key.vertices[:,0]*a>0)&((key.vertices[:,2]+r)*b>0)]
                edge = edge[edge[:,1].argsort()]
                u,v = edge
                corner = u+(v-u)*(y-u[1])/(v[1]-u[1])
                assert np.linalg.norm(leaf.vertices-corner,axis=1).min()<1e-7


@pytest.mark.parametrize('r,h',[(9,16),(15,9)])
def test_ring(r,h):
    p = stock(r,h)
    check(p,r,h)
    volume = sum(m.volume for group in p.values() for m in group if m is not p['drawkey'][0])
    assert np.isclose(volume,2*r*k.SPLAY*.64*.72-.24*.08*.72)


@pytest.mark.parametrize('fault',['missing','up','drawkey','underlap','overlap','backing'])
def test_damage(fault):
    p = stock(9,16)
    if fault=='missing':
        p['drawkey'].clear()
    elif fault=='up':
        p['drawkey'][0].apply_translation([0,.1,0])
    else:
        p[fault][0].apply_translation([.1,0,.3])
    with pytest.raises((AssertionError,ValueError)):
        check(p,9,16)


def test_precinct():
    c = Counter(r for r,m in timber_monuments.builder('kaidanin')())
    assert c['underlap']==c['overlap']==c['drawkey']==16
    assert c['fringe']==104 and c['fanrib']==5952 and c['lacquer']==576
    assert c['hanger']==48 and c['throne']==1 and sum(c.values())>25000
