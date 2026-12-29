from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.petajavesi_soitto import scarf, radius, turn, T
from core.architecture.timber_monuments import builder


def fit(parts,r):
    for s in (-1,1):
        pin = next(m for role,m in parts if role=='drift' and s*m.centroid[2]>0)
        # Interpolate the four actual arrises at both faces of the crib.
        ends = sorted(pin.vertices.tolist(),key=lambda p:(p[2],p[1]-.15*p[2],p[0]))
        assert np.allclose(pin.bounds[:,0],[r-.63,r+.63])
        for t in (-.5,.5):
            for a,b in np.array(ends).reshape(4,2,3):
                p = a+(b-a)*(r+t-a[0])/(b[0]-a[0])
                m = parts[int(p[1]>.4+.15*p[2])][1]
                assert np.min(np.linalg.norm(m.vertices-p,axis=1))<1e-8


@pytest.mark.parametrize('index,axis',list(product(range(4),range(3))))
def test_damage(index,axis):
    parts = list(scarf(10))
    parts[index][1].apply_translation(np.eye(3)[axis]*.03)
    with pytest.raises(AssertionError):
        fit(parts,10)


def test_closed_courses():
    for j in range(30):
        r = radius(j)
        parts = list(scarf(r))
        fit(parts,r)
        assert all(m.is_volume for _,m in parts)
        assert sum(m.volume for _,m in parts)==pytest.approx(2*T*r*.8+2*.26*.2*.26)
        assert r-radius(j+1)<.5
        adjacent = next(turn(scarf(r),1))[1]
        for x,y in product((r-.5,r+.5),(0,.8)):
            for m in (parts[1][1],adjacent):
                assert np.min(np.linalg.norm(m.vertices-[x,y,T*x],axis=1))<1e-8


def test_church():
    c = Counter(role for role,_ in builder('petajavesi_soitto')())
    assert c['heel']==c['toe']==240 and c['drift']==c['batten']==480
    assert c['pipe']==39 and c['ivory']==52 and c['pew']==720
