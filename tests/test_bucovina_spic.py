from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bucovina_spic import fork, mantle
from core.architecture.timber_monuments import builder


def check(parts,w):
    for m,z in zip(parts,[.48,.22,.62]):
        for p in product((-w,w),(.42-w,.42+w),(-z,z)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m in parts[:2]:
        for p in product((-.48,.48),(0,.84),(-.22,.22)):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('w',[.05,.09,.15])
def test_fork(w):
    parts = [m for _,m in fork(w)]
    check(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = .96**2*3.84 + (5.4-.96)*.44*.84 + .28*(2*w)**2
    assert sum(m.volume for m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('i,d',list(product(range(3),repeat=2)))
def test_damage(i,d):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(np.eye(3)[d]*.12)
    with pytest.raises(AssertionError):
        check(parts,.09)


@pytest.mark.parametrize('args',[(16,10,15,7,20),(12,6,27,7,20),(8,.25,39,17,36)])
def test_mantle(args):
    grid = np.array([m.vertices for _,m in mantle(*args)]).reshape(8,args[-1],22,8,3)
    for a,b in [(grid[:,1:],grid[:,:-1]),(grid[:,:,1:],grid[:,:,:-1]),
                (grid[:,:,-1],np.roll(grid[:,:,0],-1,axis=0))]:
        dist = np.linalg.norm(a[...,None,:]-b[...,None,:,:],axis=-1)
        assert ((dist<1e-8).sum(axis=(-1,-2))==4).all()


def test_harvest():
    c = Counter(r for r,m in builder('bucovina_spic')())
    assert c['spoke']==c['hammer']==c['peg']==c['star']==24
    assert c['bench']==280 and c['hip']==608 and c['king']==22
