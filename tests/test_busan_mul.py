from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.busan_mul import bracket, tile
from core.architecture.timber_monuments import builder


def fit(parts,w):
    arm,left,p,right,q = parts
    def check(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
    for a,rail,pin in [(-1,left,p),(1,right,q)]:
        for s,t in product((-1,1),repeat=2):
            for m in (arm,rail):
                check(m,.36*s,.4,a+.4*t)
                check(m,w*s,.4,a+w*t)
            for h in (-.18,1.18):
                check(pin,w*s,h,a+w*t)


@pytest.mark.parametrize('w',[.05,.09,.14])
def test_housings(w):
    parts = [m for _,m in bracket(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,0,2,0,2]
    assert sum(m.volume for m in parts)==pytest.approx(.72*.8*4+2*(4*.8-.72*.8*.8+.36*(2*w)**2))


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in bracket()]
    parts[i].apply_translation(.12*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.09)


def test_hips():
    for i in range(16,55):
        x,z = i/4,(i-16)//2*.5
        m = tile(x,z)
        assert m.is_volume
        for d,a,b in [(0,.25,0),(2,0,.5)]:
            n = tile(x+a,z+b)
            np.testing.assert_allclose(m.vertices[m.vertices[:,d]==m.bounds[1,d]],
                                       n.vertices[n.vertices[:,d]==n.bounds[0,d]])


def test_bridge():
    c = Counter(role for role,m in builder('busan_mul')())
    assert c['arm']==c['pillar']==36 and c['pin']==c['rail']==72
    assert c['seat']+c['bench']==792 and c['tread']==60
    assert c['cap']+c['kawara']==13440
