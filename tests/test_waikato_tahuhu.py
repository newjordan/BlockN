from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.waikato_tahuhu import joint
from core.architecture.timber_monuments import builder


def fit(parts,t):
    fork,heel,nose,key = parts
    for x,d in product((-1,-.55,.55,1),(0,1)):
        z = -.16+d*(.32+t*x)
        for y in (13.46,13.84):
            p = [x,y,z]
            assert np.linalg.norm(fork.vertices-p,axis=1).min()<1e-9
            a,b,c = key.vertices.T
            line = key.vertices[(b==y)&((c>0)==d)]
            assert len(line)==2
            q = line[line[:,0].argsort()]
            assert np.linalg.norm(np.array([1.45-x,x+1.45])@q/2.9-p)<1e-9
            if abs(x)<1:
                lap = heel if y<13.65 else nose
                assert np.linalg.norm(lap.vertices-p,axis=1).min()<1e-9
                assert np.linalg.norm(lap.vertices-[x,13.65,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in joint()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('t',[0,.05,.09])
def test_stock(t):
    parts = [m for _,m in joint(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*2*1.6+.9*1.3*1.6+8*1.1*1.3+.9*.38*.32)


def test_precinct():
    c = Counter(r for r,m in builder('waikato_tahuhu')())
    assert c['fork']==c['cotter']==c['heart']==18
    assert c['mat']==342 and c['rib']==144 and c['shell']>=3168
