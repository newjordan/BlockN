from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.karelia_runo import ring
from core.architecture.timber_monuments import builder


def fit(parts,p):
    for n,(x,z) in enumerate(product((-4,4),repeat=2)):
        for u,v in product((-p,p),repeat=2):
            for i,h in ((2 if z<0 else 0,0),(3 if x<0 else 1,.5),(4+n,-.22),(4+n,.79)):
                vertices = parts[i][1].vertices
                assert np.linalg.norm(vertices-[x+u,h,z+v],axis=1).min()<1e-8
                if i<4:
                    assert np.linalg.norm(vertices-[x+u,.25+.25*u,z+v],axis=1).min()<1e-8


@pytest.mark.parametrize('p',[.05,.10,.15])
def test_beds(p):
    parts = list(ring(4,p))
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(4*(9.6*.6*.5-.6**2*.5+.51*(2*p)**2))


@pytest.mark.parametrize('i,d',list(product(range(8),range(3))))
def test_damage(i,d):
    parts = list(ring(4,.1))
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.1)


def test_church():
    c = Counter(role for role,m in builder('karelia_runo')())
    assert c['bronze']==c['drift']==20 and c['seat']==116
    assert c['spruce']+c['honey']==4*(2*77-5)+12*12
    assert c['silver']+c['ash']+c['smoke']>9000
