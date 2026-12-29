from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.paro_taktsang import anchor
from core.architecture.timber_monuments import builder


def fit(parts,w):
    for m,x in product(parts[:2],[-.4,.4]):
        for z in (-2.6,-2,-1,-.4):
            assert np.linalg.norm(m.vertices-[x,.78,z],axis=1).min()<1e-7
    for s,t in product([-1,1],repeat=2):
        for i,x in [(int(s>0),.4),(2,.7)]:
            point = [x,.42+w*s,-1.5+w*t]
            assert np.linalg.norm(parts[i].vertices-point,axis=1).min()<1e-7


@pytest.mark.parametrize('w',[.08,.13,.18])
def test_returns(w):
    parts = [m for _,m in anchor(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.8*12+.6*(2*w)**2)


@pytest.mark.parametrize('i,axis',list(product(range(3),repeat=2)))
def test_damage(i,axis):
    parts = [m for _,m in anchor()]
    parts[i].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.13)


def test_landings():
    parts = list(builder('paro_taktsang')())
    c = Counter(r for r,m in parts)
    assert c['hook']==c['root']==c['drift']==27*9
    assert c['tread']==128 and c['cedar']==27*27
    decks = [m.bounds for r,m in parts if r=='board' and m.bounds[1,2]==5]
    for r,m in parts:
        if r=='board' and m.bounds[0,2]==5:
            x,y,_ = m.bounds[1]
            assert any(a[0]<=x<=b[0] and abs(b[1]-y)<1e-7 for a,b in decks)
