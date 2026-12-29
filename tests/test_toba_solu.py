from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toba_solu import carrier, roof, crest
from core.architecture.timber_monuments import builder


def fit(parts):
    fork,seat,*bands = parts
    for band in bands:
        lo,hi = band.bounds[:,2]
        for z in (lo,hi):
            for x,y in product([-.6,.6],[-.42,-.42+hi-lo]):
                assert np.linalg.norm(band.vertices-[x,y,z],axis=1).min()<1e-7
                assert np.linalg.norm(fork.vertices-[x,y,z],axis=1).min()<1e-7
        assert band.vertices[:,1].max()-(hi-lo)==pytest.approx(seat.bounds[1,1])
    assert np.allclose(seat.bounds,[[-.3,0,-.5],[.3,.7,.5]])


@pytest.mark.parametrize('w',[.04,.06,.1])
def test_ports(w):
    parts = [m for _,m in carrier(w=w)]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2,2,0,0]
    assert sum(m.volume for m in parts[:2])==pytest.approx(1.2*(12.7-2*w*w))


@pytest.mark.parametrize('i,a',list(product(range(4),range(3))))
def test_damage(i,a):
    parts = [m for _,m in carrier()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts)


def test_skin():
    parts = [m for r,m in roof() if r not in ('rib','spine')]
    for i,m in enumerate(parts):
        for j in (i+1 if i%36!=35 else len(parts),i+36):
            if j<len(parts):
                assert (np.linalg.norm(m.vertices[:,None]-parts[j].vertices,axis=2)<1e-7).sum()==4
    assert crest(-12)==crest(12)==23.65


def test_races():
    c = Counter(r for r,_ in builder('toba_solu')())
    assert (c['pile'],c['fork'],c['lash'],c['spine'])==(114,38,76,36)
    assert (c['riser'],c['bench'])==(648,70)
