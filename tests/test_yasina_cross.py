from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.yasina_cross import hooks, turn, T
from core.architecture.timber_monuments import builder


def fit(parts,r):
    lower,upper,key = (m for _,m in parts)
    def contact(m,p):
        assert np.min(np.linalg.norm(m.vertices-p,axis=1))<1e-8
    for x in (r-.48,r+.48):
        for s in (-1,1):
            for y in (.36,.6):
                p = [x,y,s*.16]
                contact(key,p)
                contact(lower if s>0 else upper,p)
            for m in (lower,upper):
                for y in (.24,.72):
                    contact(m,[x,y,s*.56])


@pytest.mark.parametrize('index,axis',list(product(range(3),range(3))))
def test_damage(index,axis):
    parts = list(hooks(8.5))
    parts[index][1].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,8.5)


@pytest.mark.parametrize('r',[4.5,6.5,8.5])
def test_transition(r):
    parts = list(hooks(r))
    fit(parts,r)
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(.96**2*2*T*r)
    for m in (parts[1][1],next(turn(hooks(r),1))[1]):
        for x,y in product((r-.48,r+.48),(0,.96)):
            assert np.min(np.linalg.norm(m.vertices-[x,y,T*x],axis=1))<1e-8


def test_sanctuary():
    c = Counter(role for role,_ in builder('yasina_cross')())
    assert c['lower']==c['upper']==c['lock']==120
    assert c['mast']==40 and c['cross']==25 and c['post']==12 and c['bench']==64
