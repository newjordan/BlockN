from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture import bodensee_hag as lake
from core.architecture.timber_monuments import builder


def fit(p,w):
    for n,z in enumerate((-3,0,3)):
        for s,t,u in product((-1,1),repeat=3):
            for i,d in [(2*n,.25),(2*n,.15),(6,.15),(2*n+1,.4)]:
                x = s*d
                corner = [x,2.9+t*w*(.5-.4*x),z+u*w/2]
                assert np.linalg.norm(p[i].vertices-corner,axis=1).min()<1e-8


@pytest.mark.parametrize('w',[.05,.08,.12])
def test_fork(w):
    p = [m for _,m in lake.bent(w)]
    fit(p,w)
    assert all(m.is_volume and m.body_count==1 for m in p)
    assert [m.euler_number for m in p]==[-2,2]*3+[-4]
    assert sum(m.volume for m in p)==pytest.approx(
        3*(.5*.46*4.1-.3*.46*.4)+8.9*.3*.4+3*.3*w*w)


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_shift(i,d):
    p = [m.copy() for _,m in lake.bent()]
    p[i].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(p,.08)


def test_weave():
    parts = [m for _,m in lake.panel(4)]
    for j,m in enumerate(parts[16:]):
        assert m.is_volume and m.body_count==1
        for i,stake in enumerate(parts[:16]):
            for x in stake.bounds[:,0]:
                z = m.vertices[m.vertices[:,0]==x,2]*(-1)**(i+j)
                assert min(z)==pytest.approx(.03)
                assert max(z)==pytest.approx(.056)


def test_village():
    assert builder('bodensee_hag') is lake.members
    c = Counter(r for r,m in lake.members())
    assert c['fork']==c['key']==3*c['bearer']==150
    assert c['stake']==1600 and c['rafter']==860 and c['walk']==300
