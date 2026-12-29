from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hue_nhac import scarf, roof
from core.architecture.timber_monuments import builder


def fit(parts,w):
    tie,left,pin,right,key = parts
    for s,jack,dog in [(-1,left,pin),(1,right,key)]:
        assert np.allclose(dog.bounds,[[8*s-w,.5-w,-.62],[8*s+w,.5+w,.62]])
        for m,d in [(tie,-1),(jack,1)]:
            for x,y in [(7,.32),(7,.68),(9,.32),(9,.68),(8-w,.5+d*w),(8+w,.5+d*w)]:
                for z in (-.4,.4):
                    assert np.min(np.linalg.norm(m.vertices-[s*x,y,z],axis=1))<1e-8


@pytest.mark.parametrize('w',[.07,.12,.16])
def test_profile(w):
    parts = [m for _,m in scarf(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(32*.8+2*.44*(2*w)**2)


@pytest.mark.parametrize('i,axis',list(product(range(5),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(.035*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_courses():
    tiles = [m.vertices for r,m in roof(18) if r in ('jade','amber','clay')]
    grid = np.array(tiles).reshape(68,64,8,3)
    for axis in (0,1):
        a,b = np.moveaxis(grid,axis,0)[:-1],np.moveaxis(grid,axis,0)[1:]
        same = np.linalg.norm(a[...,None,:]-b[...,None,:,:],axis=-1)<1e-7
        assert (same.sum(axis=(-2,-1))==4).all()


def test_orchestra():
    c = Counter(role for role,_ in builder('hue_nhac')())
    assert c['tie']==51 and c['dog']==c['jack']==102
    assert c['seat']==228 and c['collar']==306 and c['roll']==13056
