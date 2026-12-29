from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chiloe_curva import knee, frame
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for axis in (0,1):
        for short,long,z in product((-1,0),(2,2.7),(-d,d)):
            p = (short,long,z) if not axis else (long,short,z)
            for m in (parts[0],parts[1+axis]):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9
        for short,long in product((-1.2,-1),(2.2,2.5)):
            for m,h in [(parts[0],d),(parts[3+axis],.68)]:
                for z in (-h,h):
                    p = (short,long,z) if not axis else (long,short,z)
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in knee()]
    parts[i].apply_translation(.03*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.18)


@pytest.mark.parametrize('d',[.14,.18,.24])
def test_fit(d):
    parts = [m for _,m in knee(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(16+2*d*(8.13-1.4)+2*.2*.3*1.36)


def test_portal():
    ties = [m.bounds[:,0] for role,m in frame() if role=='tie']
    np.testing.assert_allclose(ties,[[-6,0],[0,6]])


def test_fleet():
    c = Counter(r for r,m in builder('chiloe_curva')())
    assert c['knee']==c['post']==c['tie']==78 and c['lock']==156
    assert c['clapper']==3 and c['mast']==120 and c['seat']==90
    assert c['ash']+c['silver']+c['slate']==3*(2200-162+26*48)
