from collections import Counter, defaultdict
import numpy as np
import pytest
from core.architecture import kawamachi as k, timber_monuments


def group(parts):
    p = defaultdict(list)
    for role,m in parts:
        p[role].append(m)
    return p


def fit(p):
    tie, = p['crosshead']
    assert tie.is_volume
    for s,post,key in zip((-1,1),p['guide'],p['drawkey'],strict=True):
        for x in (-.16,.16):
            for radius in (.22,.82):
                z = s*radius
                y = 7.69-.2*(radius-.22)
                for m,h in [(post,7.2),(post,7.75),(tie,7.2),(tie,y)]:
                    assert np.linalg.norm(m.vertices-[x,h,z],axis=1).min()<1e-7
                corners = key.vertices[np.isclose(key.vertices[:,0],x)]
                for a,b in ((0,1),(2,3)):
                    u,v = corners[[a,b]]
                    q = u+(v-u)*(z-u[2])/(v[2]-u[2])
                    assert np.isclose(q[1],7.75 if a else y)
        assert key.bounds[0,2]<=s*.52-.3+1e-7 and key.bounds[1,2]>=s*.52+.3-1e-7
    assert np.isclose(tie.volume,.44*.6*.49+2*.6*.32*.43)


def test_wedge():
    fit(group(k.guide()))


@pytest.mark.parametrize('fault',['missing','withdrawn','guide','crosshead','drawkey','reversed'])
def test_damage(fault):
    p = group(k.guide())
    if fault=='missing':
        p['drawkey'].pop()
    elif fault=='withdrawn':
        p['drawkey'][0].apply_translation([0,0,-.1])
    elif fault=='reversed':
        p['drawkey'].reverse()
    else:
        p[fault][0].apply_translation([0,.04,0])
    with pytest.raises((AssertionError,ValueError)):
        fit(p)


@pytest.mark.parametrize('lift',[0,.6,1.2,1.8,2.4])
def test_lift(lift):
    p = group(k.sluice(lift))
    assert len(p['leaf'])==12
    for i,m in enumerate(p['leaf']):
        assert np.allclose(m.bounds,[[-4.12,lift+i*.3,-.2],[4.12,lift+(i+1)*.3,.2]])
    assert p['leaf'][-1].bounds[1,1]<=p['barrel'][0].bounds[0,1]+1e-8
    for rope in p['rope']:
        assert np.allclose(rope.bounds[:,1],[lift+3.6,6.6])
    with pytest.raises(ValueError):
        list(k.sluice(2.5))


def test_castle():
    assert timber_monuments.builder('kawamachi') is k.members
    c = Counter(r for r,m in k.bridge_keep())
    assert c['shinbashira']==2 and c['tread']==80
    assert c['summer']==4 and c['pier']==12 and c['bearer']==15
