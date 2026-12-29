from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bugis_sao import landing
from core.architecture.timber_monuments import builder


def fit(parts,t):
    rail = parts[0]
    for s,i in [(-1,1),(1,3)]:
        pier,key = parts[i:i+2]
        for y,z in product((2.2,2.8),(-.24,.24)):
            for x in (2,2.8):
                assert np.linalg.norm(pier.vertices-[s*x,y,z],axis=1).min()<1e-9
        for y,z,d in product((2.2,2.8),(-.12,.12),(0,1)):
            p = [s*(2.8+d*(.26+t*(y-2.5))),y,z]
            assert np.linalg.norm(rail.vertices-p,axis=1).min()<1e-9
            x,v,w = key.vertices.T
            line = key.vertices[(w==z)&((abs(x)>2.8)==d)]
            assert len(line)==2
            q = line[line[:,1].argsort()]
            assert np.linalg.norm(np.array([3.1-y,y-1.9])@q/1.2-p)<1e-9


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in landing()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('t',[.08,.12,.16])
def test_stock(t):
    parts = [m for _,m in landing(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*.8**2*4.7+5.4*.6*.48+2*.6*.26*.24)


def test_court():
    c = Counter(r for r,m in builder('bugis_sao')())
    assert c['pier']==c['tusk']==28 and c['bearer']==14
    assert c['step']==210 and c['seat']==546 and c['king']==49
