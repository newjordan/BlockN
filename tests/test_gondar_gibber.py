from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gondar_gibber import truss, roof
from core.architecture.timber_monuments import builder


def check(parts,w):
    chord,king,*pins = parts
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for h,pin in zip((.28,.82),pins):
        for x,y,s in product((-w,w),(h-w,h+w),(-1,1)):
            corner(pin,(x,y,s*.86))
            corner(chord,(x,y,s*.62))
            for m in (king,chord):
                corner(m,(x,y,s*.28))
    for p in product((-.4,.4),(0,1.1),(-.28,.28)):
        for m in (king,chord):
            corner(m,p)


@pytest.mark.parametrize('w',[.05,.09,.14])
def test_shoulder(w):
    parts = [m for _,m in truss(w)]
    check(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(18*1.1*1.24+6*1.2*.88+.8*.56+2*.48*(2*w)**2)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in truss()]
    parts[i].apply_translation(np.eye(3)[d]*.12)
    with pytest.raises(AssertionError):
        check(parts,.09)


def test_monitor_seams():
    grid = np.array([m.vertices for _,m in roof(-10,10,-11,10,lambda x,z:28.5-.75*abs(x))]).reshape(40,42,8,3)
    for a,b in [(grid[1:],grid[:-1]),(grid[:,1:],grid[:,:-1])]:
        dist = np.linalg.norm(a[...,None,:]-b[...,None,:,:],axis=-1)
        assert ((dist<1e-8).sum(axis=(-1,-2))==4).all()


def test_feast():
    c = Counter(r for r,m in builder('gondar_gibber')())
    assert c['chord']==c['king']==21 and c['drift']==c['column']==42
    assert c['seat']==228 and c['head']==160 and c['rush']+c['straw']==12208
