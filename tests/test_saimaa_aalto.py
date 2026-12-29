from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.saimaa_aalto import shoe, frame
from core.architecture.timber_monuments import builder


def fit(parts,t):
    sill,heel,ash,rowan = parts
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m,x,y,z in product([sill,heel],[.5,2.5],[5,6],[-.38,.38]):
        corner(m,x,y,z)
    for key,a,s in [(ash,.8,1),(rowan,1.8,-1)]:
        for x,d in product([a,a+.4],[-1,1]):
            for m,z in [(heel,d*.38),(key,d*1.18)]:
                corner(m,x,5,z)
                corner(m,x,4.6+t*s*z,z)


@pytest.mark.parametrize('t',[.08,.13,.18])
def test_tusks(t):
    parts = [m for _,m in shoe(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[0,-2,2,2]
    assert sum(m.volume for m in parts)==pytest.approx(3*4*1.64+2*.78*.76+2*.4*.4*1.6)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in shoe()]
    parts[i].apply_translation(.1*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.13)


def test_web_contacts():
    for z in range(0,13,2):
        pieces = list(frame(z))
        for role,face,side in [('bow',min,max),('spring',max,min)]:
            chords = [m for r,m in pieces if r==role]
            for r,m in pieces:
                if r!='ray':
                    continue
                for x,y,_ in sorted(m.vertices,key=lambda p:p[1],reverse=side==max)[:4]:
                    v = chords[int(x)-3].vertices
                    a,b = [face(v[v[:,0]==i,1]) for i in (int(x),int(x)+1)]
                    assert y==pytest.approx(a+(b-a)*(x%1))


def test_opera():
    c = Counter(r for r,m in builder('saimaa_aalto')())
    assert c['heel']==c['ash']==c['rowan']==37
    assert c['ray']==c['bow']==c['spring']==999
    assert c['gold']+c['jade']+c['pine']==7776
    assert c['seat']==3584 and c['tread']==2560
