from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.punakha_utse import console
from core.architecture.timber_monuments import builder


def fit(parts):
    def seat(mesh,p):
        assert np.linalg.norm(mesh.vertices-p,axis=1).min()<1e-8
    keys = sorted(parts[3:],key=lambda m:m.centroid[1])
    for i,h in enumerate((.33,.66)):
        for x in (-.24,.24):
            for j,s in enumerate((-1,1)):
                for z in (.185,.455):
                    p = [x,h+s*.1,z]
                    seat(keys[i],p)
                    seat(parts[i+j],p)
                for z in (-.84,-.48):
                    seat(parts[i+j],[x,h+.1,z])


@pytest.mark.parametrize('index,axis',list(product(range(5),range(3))))
def test_damage(index,axis):
    parts = [m for _,m in console()]
    parts[index].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in console()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.48*.99*(1.56+1.74))


def test_utse():
    c = Counter(role for role,_ in builder('punakha_utse')())
    assert c['root']==c['elbow']==c['beak']==176 and c['butterfly']==352
    assert c['mast']==128 and c['girder']==32
