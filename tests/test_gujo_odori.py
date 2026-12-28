from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gujo_odori import scarf, path
from core.architecture.timber_monuments import builder


def seats(parts):
    def has(m,x,y,z):
        return np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1))
    for m,y,zmax in zip(parts,[.09,.21,.09],[.13,.13,.21]):
        for z in (-zmax,zmax):
            if not (has(m,-.08,y,z) and has(m,.08+.22*z,y,z)):
                return False
    return all(has(m,x+.94*(y-.15)*np.sign(x),y,z) for m,x,z in
               product(parts[:2],[-.52,.52],[-.13,.13]) for y in ([0,.15] if x>0 else [.15,.3]))


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(index,shift):
    parts = [m for _,m in scarf()]
    assert seats(parts)
    parts[index].apply_translation(shift)
    assert not seats(parts)


def test_key():
    parts = [m for _,m in scarf()]
    assert all(m.is_volume for m in parts)
    assert np.isclose(sum(m.volume for m in parts),3*.3*.26+.16*.12*.16)
    key = parts[-1]
    key.vertices[:,2] *= -1
    key.invert()
    assert not seats(parts)


def test_crossings():
    # Endpoints bound both linear interpolants within every overlapping bay.
    overlap = []
    for i in range(48):
        a,b = [np.array(path(j,1))-path(j,-1) for j in (i,i+1)]
        if min(abs(a[1]),abs(b[1]))<=5:
            assert a[0]*b[0]>0 and min(abs(a[0]),abs(b[0]))-.65-1.4>5
            overlap.append(i)
    assert overlap==[6,7,8,9,22,23,24,25,38,39,40,41]
    counts = Counter(r for r,m in builder('gujo_odori')())
    assert counts['drift']==counts['heel']==counts['nose']==192
    assert counts['bench']==1280 and counts['cord']==220
    assert counts['girder']==288 and counts['kawara']==34160
