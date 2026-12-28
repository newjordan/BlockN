from collections import Counter
import numpy as np
import pytest
from core.architecture.bima import capital, canopy
from core.architecture.timber_monuments import builder


def seated(parts):
    shoulder,neck,*plates = parts
    origin = shoulder.bounds.mean(0)+[0,.225,0]
    if not np.allclose(neck.bounds-origin,[[-.2,0,-.2],[.2,.4,.2]]):
        return False
    for i,m in enumerate(plates):
        v = m.vertices-origin
        if not np.allclose(np.unique(v[:,1].round(6)),np.array([0,.2])+.2*(i//2)):
            return False
        if np.isclose(np.linalg.norm(v[:,::2],axis=1),np.sqrt(.08)).sum()!=4:
            return False
        # Both halves must share all four edges of the two scarf faces.
        if i%2 and sum(np.any(np.all(np.isclose(p,plates[i-1].vertices),axis=1)) for p in m.vertices)!=8:
            return False
    return True


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(i,shift):
    parts = [m for r,m in capital()]
    assert seated(parts)
    parts[i].apply_translation(shift)
    assert not seated(parts)


def test_fill():
    parts = [m for r,m in capital()]
    assert sum(m.volume for m in parts[1:])==pytest.approx(.2*(2.5**2+2.1**2))
    parts[2].apply_scale([1,1,-1])
    assert not seated(parts)


def test_bearing():
    stock = list(canopy())
    ring = next(m for r,m in stock if r=='ring')
    top = ring.vertices[ring.vertices[:,1]>12.6]
    seat = np.interp(-6.08,sorted(top[:,2]),sorted(top[:,1]))
    feet = [m.bounds[0,1] for r,m in stock if r=='rib' and np.isclose(m.bounds[0,2],-6.08)]
    assert len(feet)==9 and np.allclose(feet,seat)


def test_precinct():
    c = Counter(r for r,m in builder('bima')())
    assert c['stilt']==81 and c['shield']==c['cross']==162
    assert c['mast']==9 and c['bin']==2304 and c['straw']+c['husk']==27648
