from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.segou_bala import rack, gourd
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for s,p in ((-1,1),(1,4)):
        for i in (1,2):
            for a,b in product((-1,1),repeat=2):
                x = s*4.6+(2*i-3)*.22+a*t/2
                slope = s*(2*i-3)*.24
                for index,z in ((p+i,.72),(p,.5),(p,.24),(0,.24)):
                    for d in (-1,1):
                        v = [x,3.6+b*t/2+d*z*slope,d*z]
                        assert np.linalg.norm(parts[index][1].vertices-v,axis=1).min()<1e-8


@pytest.mark.parametrize('t',[.1,.14,.18])
def test_fork(t):
    parts = list(rack(t))
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    stock = 2*.96*(4-.48*.8)+11.2*.8*.48
    assert sum(m.volume for _,m in parts)==pytest.approx(stock+4*.44*t*t)


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_damage(i,d):
    parts = list(rack())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.14)


def test_resonator():
    m = gourd()
    assert m.is_volume and m.euler_number==2
    # At neck height an axial slice must cut both inner and outer walls.
    loops = m.section([0,1,0],[0,1.2,0]).discrete
    assert len(loops)==2 and all(np.allclose(a[0],a[-1]) for a in loops)


def test_amphitheatre():
    c = Counter(r for r,m in builder('segou_bala')())
    assert c['rail']==104 and c['fork']==208 and c['drift']==416
    assert c['key']==c['gourd']+c['ochre']==364
    assert c['seat']==560 and c['tread']==256 and c['king']==18
