from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sendai_sasa import fork, journal, gimbal
from core.architecture.timber_monuments import builder


def fit(parts):
    saddle,key,cap,shaft = parts
    for x,z in product((-.29,.29),(-.65,-.25,.25,.65)):
        for m,heights in [(saddle,(.25,.55)),(key,(.25,.4+.13*z)),(cap,(.4+.13*z,.55))]:
            for y in heights:
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    np.testing.assert_allclose(shaft.bounds,[[-1.75,-.25,-.25],[.55,.25,.25]])


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in (*fork(),*journal(-1.75))]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_wedges():
    stock = [m for _,m in fork()]
    assert all(m.is_volume for m in stock)
    assert sum(m.volume for m in stock)==pytest.approx(.8*(1.3*1.4-.5*1)+.58*.3*(1.72-.8))


def test_nested_axes():
    for a,b in product(np.linspace(-.06,.06,5),np.linspace(-.085,.085,5)):
        parts = list(gimbal(a,b))
        for role,m in parts:
            if role=='axle':
                centers = m.vertices[np.linalg.norm(m.vertices-m.vertices.mean(0),axis=1).argsort()[:2]]
                direction = centers[0]-centers[1]
                assert np.linalg.norm(np.cross(direction,centers[0]))<1e-8
                assert sum(np.linalg.norm(n.bounds.mean(0)-centers.mean(0))<1 for r,n in parts if r=='fork')==1
            if role in ('rose','ivory','blue','jade','gold'):
                assert abs(m.vertices[:,[0,2]]).max()<4.1
        hub = next(m for r,m in parts if r=='hub')
        end = hub.vertices[hub.vertices[:,0]>0].mean(0)/2.25
        np.testing.assert_allclose(end,[np.cos(b),np.sin(b)*np.cos(a),np.sin(b)*np.sin(a)],atol=1e-8)


def test_precinct():
    c = Counter(role for role,_ in builder('sendai_sasa')())
    assert c['fork']==c['axle']==c['key']==c['cap']==28
    assert c['sun']==7 and c['mast']==14 and c['kawara']==19*4*50*11
    assert sum(c[r] for r in ('rose','ivory','blue'))==7*36*14
