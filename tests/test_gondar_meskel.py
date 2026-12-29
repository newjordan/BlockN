from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gondar_meskel import scarf, ROOFS, bay
from core.architecture.timber_monuments import builder


def fit(parts,roof):
    a,b,h,p = roof
    c = (a+b)/2
    def contact(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,h+y-z*p,z],axis=1).min()<1e-8
    for sign,pin in zip((-1,1),parts[2:4]):
        for x,y in product((-.36,.36),(-.59,-.41)):
            for m in [parts[int(y>-.5)]]:
                contact(m,x,y,c+sign*1.28)
        for x,y,d in product((-.54,.54),(-.59,-.41),(1.16,1.4)):
            contact(pin,x,y,c+sign*d)
    for x,z in product((-.085,.085),(c-.12,c+.12)):
        contact(parts[-1],x,-1.25,z)
        contact(parts[0],x,-1,z)
        contact(parts[1],x,0,z)


@pytest.mark.parametrize('i,axis',list(product(range(5),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in scarf(*ROOFS[1])]
    parts[i].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,ROOFS[1])


@pytest.mark.parametrize('roof',[(3,16,30,.8),ROOFS[1]])
def test_stock(roof):
    parts = [m for _,m in scarf(*roof)]
    fit(parts,roof)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.72*(roof[1]-roof[0])+2*.36*.18*.24+.17*.25*.24)


def test_bearings():
    beams = [m for r,m in bay(0) if r=='beam']
    for j,m in enumerate(beams):
        _,_,peak,pitch = ROOFS[j//3]
        for z in m.bounds[:,2]:
            assert max(y for _,y,r in m.vertices if r==z)==pytest.approx(peak-pitch*z-1)


def test_cones():
    c = Counter(r for r,m in builder('gondar_meskel')())
    assert c['head']==c['heel']==c['key']==72 and c['pin']==144
    assert c['beam']==288 and c['post']==264
    assert c['hay']+c['reed']+c['ochre']==17760
