from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sibiu_breasla import dragon, spiral
from core.architecture.timber_monuments import builder


def fit(parts,p):
    for i,(_,m) in enumerate(parts):
        for j,(x,z) in enumerate(((-.17,-1.54),(.17,-1.26))):
            if i>=2 and j!=i-2:
                continue
            for dx,dz,y in product((-p,p),(-p,p),[(.32,.64),(0,.32),(-.1,.64),(-.1,.64)][i]):
                assert np.linalg.norm(m.vertices-[x+dx,y,z+dz],axis=1).min()<1e-8


@pytest.mark.parametrize('p',[.04,.055,.075])
def test_lap(p):
    parts = list(dragon(p))
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx((.8*5.05+.7*4.8-.8*.7)*.64+2*.1*(2*p)**2)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(dragon())
    parts[i][1].apply_translation(.05*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.055)


def test_winders():
    stairs = sorted((m for role,m in spiral(6) if role=='tread'),key=lambda m:m.bounds[0,1])
    for a,b in zip(stairs,stairs[1:]):
        distances = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
        assert (distances<1e-8).sum()==2
    assert stairs[-1].bounds[1,1]==pytest.approx(28.8)


def test_guild():
    c = Counter(role for role,_ in builder('sibiu_breasla')())
    assert c['pin']==112 and c['dragon']==c['trimmer']==56
    assert c['tread']==336 and c['bridge']==168 and c['hip']==12
    assert c['rafter']==284 and c['finial']==3
