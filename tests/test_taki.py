from collections import Counter, defaultdict
import numpy as np
import pytest
from core.architecture import taki, timber_monuments


def fan():
    p = defaultdict(list)
    for k,m in taki.fan():
        p[k].append(m)
    return p


def check(p):
    assert len(p['pin'])==4 and len(p['ear'])==8
    for i,pin in enumerate(p['pin']):
        tongue,seat,arm = (p[k][i] for k in ('tongue','seat','strutarm'))
        left,right = p['ear'][2*i:2*i+2]
        assert np.allclose([left.bounds[1,2],right.bounds[0,2]],tongue.bounds[:,2])
        for ear in (left,right):
            assert np.isclose(ear.bounds[1,1],p['girder'][0].bounds[0,1])
        for leaf in (left,tongue,right):
            for z in leaf.bounds[:,2]:
                assert pin.bounds[0,2]<z<pin.bounds[1,2]
                for x in pin.bounds[:,0]:
                    for y in pin.bounds[:,1]:
                        assert np.linalg.norm(leaf.vertices-[x,y,z],axis=1).min()<1e-7
        assert np.isclose(tongue.bounds[0,1],seat.bounds[1,1])
        assert np.isclose(arm.bounds[1,0],20)
        assert seat.is_convex and arm.is_convex
        for x,y,z in seat.vertices:
            if y<-2.36:
                assert np.isclose(y,arm.bounds[1,1]-(x-arm.bounds[0,0])*(arm.extents[1]-.8)/arm.extents[0])


@pytest.mark.parametrize('fault',['missing','pin','ear','tongue','seat','strutarm','girder'])
def test_damage(fault):
    p = fan()
    check(p)
    if fault=='missing':
        p['pin'].pop()
    else:
        p[fault][-1].apply_translation([0,.15,.32])
    with pytest.raises(AssertionError):
        check(p)


def test_suspension():
    p = defaultdict(list)
    for k,m in taki.crossing():
        p[k].append(m)
    for hanger in p['hanger']:
        x,_,z = hanger.centroid
        assert any(np.allclose([x,hanger.bounds[1,1],z-.1],v) for m in p['rope'] for v in m.vertices)
        assert np.isclose(p['bearer'][20+round(x)].bounds[1,1],hanger.bounds[0,1])


def test_precinct():
    c = Counter(k for k,m in timber_monuments.builder('taki')())
    assert c['pool']==4 and c['foam']==120 and c['deck']==160
    assert c['pin']==16 and c['strutarm']==16 and c['hanger']==14
    assert c['altar']==2 and sum(c.values())>35000
