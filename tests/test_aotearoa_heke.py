from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.aotearoa_heke import crown, waka
from core.architecture.timber_monuments import builder


def check(parts,w):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s,rib,pin in [(-1,*parts[1:3]),(1,*parts[3:])]:
        for x,y,t in product((.625-w,.625+w),(19.5-w,19.5+w),(-1,1)):
            corner(pin,(s*x,y,t))
            corner(parts[0],(s*x,y,t*.8))
            for m in (parts[0],rib):
                corner(m,(s*x,y,t*.3*(1+.6*(1-x))))
        for x,y,t in product((.25,1),(19,20),(-1,1)):
            for m in (parts[0],rib):
                corner(m,(s*x,y,t*.3*(1+.6*(1-x))))


@pytest.mark.parametrize('w',[.06,.11,.18])
def test_crown(w):
    parts = [m for _,m in crown(w)]
    check(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*2*1.6+32*.6+.8*(2*w)**2)


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in crown()]
    parts[i].apply_translation(np.eye(3)[d]*.12)
    with pytest.raises(AssertionError):
        check(parts,.11)


def test_strakes():
    grid = np.array([m.vertices for r,m in waka() if r in ('red','dark','hull') and len(m.vertices)==8]).reshape(60,2,8,8,3)
    for a,b in [(grid[1:],grid[:-1]),(grid[:,:,1:],grid[:,:,:-1])]:
        dist = np.linalg.norm(a[...,None,:]-b[...,None,:,:],axis=-1)
        assert ((dist<1e-8).sum(axis=(-1,-2))==4).all()


def test_gathering():
    c = Counter(r for r,m in builder('aotearoa_heke')())
    assert c['heke']==c['peg']==38 and c['saddle']==19 and c['heart']==7
    assert c['seat']==161 and c['paddle']==322 and c['thatch']==10792
