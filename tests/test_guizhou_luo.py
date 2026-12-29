from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.guizhou_luo import ties, turn, STEP, flight, SPLAY, roof
from core.architecture.timber_monuments import builder


def joint(w):
    tie,pin = dict(ties(w)).values()
    return [tie,dict(turn([('next',tie.copy())],STEP))['next'],pin]


def fit(parts,w):
    for i,m in enumerate(parts):
        ys = ([.22,.58],[0,.22,.58,.8],[0,.8])[i]
        for r,y,d in product([4.54,4.86],ys,[-w,0,w]):
            p = np.array([r*SPLAY*(1-abs(d)),y,-r])
            if d>0:
                p[0] *= -1
                p = [p[0]*np.cos(STEP)+r*np.sin(STEP),y,p[0]*np.sin(STEP)-r*np.cos(STEP)]
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


@pytest.mark.parametrize('w',[.04,.06,.09])
def test_stock(w):
    parts = joint(w)
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[0].volume+parts[2].volume==pytest.approx(.8*SPLAY*(5.3**2-4.1**2))


@pytest.mark.parametrize('piece,axis',list(product(range(3),range(3))))
def test_damage(piece,axis):
    parts = joint(.06)
    parts[piece].apply_translation(.13*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.06)


def test_helix():
    steps = [m for i in range(14) for role,m in turn(flight(),i*STEP,i*3.2) if role=='tread']
    assert len(steps)==224
    for a,b in zip(steps,steps[1:]):
        assert np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min()<1e-9
        assert b.bounds[1,1]-a.bounds[1,1]==pytest.approx(.2)


def test_hips():
    for i in range(13):
        tiles = [m for r,m in roof(i) if r=='kawara']
        for a,b in zip(tiles[-8:],tiles[:8]):
            right = next(turn([('tile',b)],STEP))[1]
            assert (np.linalg.norm(a.vertices[:,None]-right.vertices,axis=2)<1e-9).sum()==4


def test_build():
    counts = Counter(r for r,m in builder('guizhou_luo')())
    assert counts['tie']==counts['drift']==104
    assert counts['kawara']==16640 and counts['post']==312 and counts['stave']==384
