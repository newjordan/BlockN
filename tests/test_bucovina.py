from collections import Counter
from math import tan
import numpy as np
import pytest
from core.architecture.bucovina import course, seam, STEP, roof, _U, _V, _W
from core.architecture.timber_monuments import builder


def fit(ring,h):
    for i,m in enumerate(ring):
        for x,z in seam(i,h):
            for y in (0,.4):
                for part in (ring[i-1],m):
                    assert np.linalg.norm(part.vertices-[x,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('h',[-1,1])
@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis,h):
    ring = [m for _,m in course(h)]
    fit(ring,h)
    ring[index].apply_translation(.06*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(ring,h)


@pytest.mark.parametrize('h',[-1,1])
def test_stock(h):
    ring = [m for _,m in course(h)]
    assert all(m.is_volume and m.body_count==1 for m in ring)
    assert sum(m.volume for m in ring)==pytest.approx(.4*8*tan(STEP/2)*(5.48**2-4.52**2))
    with pytest.raises(AssertionError):
        fit(ring,-h)


@pytest.mark.parametrize('twist',[-1.24,0,1.24])
def test_winding(twist):
    for k in range(48):
        a,b = [roof((i+_U)*STEP/12,(k+_V)/48,.08*_W,10,twist) for i in (95,0)]
        np.testing.assert_allclose(a.vertices[4:],b.vertices[:4],atol=1e-12)


def test_precinct():
    c = Counter(r for r,_ in builder('bucovina')())
    assert c['fir']==c['oak']==360 and c['mast']==72
    assert c['rafter']==13824 and c['bronze']==5184
    assert sum(c[r] for r in ('slate','ash','pine','copper'))==38016
