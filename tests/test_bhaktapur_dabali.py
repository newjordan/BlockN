from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bhaktapur_dabali import shore, canopy
from core.architecture.timber_monuments import builder


def check(parts,w):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for seat,pin,h,d,s in [(parts[0],parts[1],0,0,-1),(parts[2],parts[3],5,-3,1)]:
        for x,y,z in product((-.28,.28),(h,h+s*.7),(d-.29,d+.29)):
            for m in (seat,parts[4]):
                corner(m,(x,y,z))
        for sign,a,b in product((-1,1),repeat=3):
            y,z = h+s*.35+a*w,d+b*w
            corner(pin,(sign*.82,y,z))
            corner(seat,(sign*.62,y,z))
            for m in (seat,parts[4]):
                corner(m,(sign*.28,y,z))


@pytest.mark.parametrize('w',[.06,.1,.15])
def test_two_ends(w):
    parts = [m for _,m in shore(w)]
    check(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:5])==pytest.approx(2*(1.24*1.1+.4*(2*w)**2)+5*.92*.86*.8464)


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in shore()]
    parts[i].apply_translation(np.eye(3)[d]*.12)
    with pytest.raises(AssertionError):
        check(parts,.1)


def test_octagonal_hip():
    g = np.array([m.vertices for r,m in canopy(16,9,18.45,3.55) if r!='rib']).reshape(32,16,8,3)
    a = np.sqrt(.5)
    other = g[-1]@np.array([[a,0,-a],[0,1,0],[a,0,a]])
    dist = np.linalg.norm(other[:,:,None,:]-g[0,:,None,:,:],axis=-1)
    assert ((dist<1e-8).sum(axis=(1,2))==4).all()


def test_crossing():
    c = Counter(r for r,m in builder('bhaktapur_dabali')())
    assert c['tundal']==c['shoe']==c['capital']==24 and c['bolt']==48
    assert c["pier"]==20 and c["header"]==8 and c["outrigger"]==24
    assert c['ring']==32 and c['axletree']==6 and c['tread']==50
