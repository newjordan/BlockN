from collections import Counter
from math import pi
import numpy as np
import pytest
from core.architecture.kurama_hi import pivot, members
from core.architecture.timber_monuments import builder


def fit(parts):
    mast,drive = parts[:2]
    for p in drive.vertices:
        assert np.linalg.norm(mast.vertices-p,axis=1).min()<1e-9
    for s,j in [(-1,2),(1,6)]:
        shaft,bearing,tip,key = parts[j:j+4]
        for m,ends in [(shaft,[.38,.92]),(bearing,[.41,.89]),(tip,[.92,1.2])]:
            np.testing.assert_allclose(m.bounds[:,0],sorted(s*np.array(ends)))
        assert np.isclose(np.linalg.norm(shaft.vertices[:,1:],axis=1),.24).sum()==96
        bore = np.linalg.norm(bearing.vertices[:,1:],axis=1)
        assert np.sum(np.isclose(bore,.242))==96
        assert np.allclose(tip.bounds[:,1:], [[-.16,-.16],[.16,.16]])
        assert np.allclose(key.bounds[:,1],[-.44,.44])
        for x,y,z in key.vertices:
            h = np.sign(y)*.16
            u = x if abs(x)<1 else x+s*.08*(h-y)
            assert np.linalg.norm(tip.vertices-[u,h,z],axis=1).min()<1e-9


@pytest.mark.parametrize('index',range(10))
@pytest.mark.parametrize('axis',range(3))
def test_displacement(index,axis):
    parts = [m for _,m in pivot()]
    fit(parts)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_cut_volume():
    parts = [m for _,m in pivot()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[0].volume+parts[1].volume==pytest.approx(.76**2*10.8)
    for tip in parts[4::4]:
        assert tip.volume==pytest.approx(.28*.32**2-.12**2*.32)


def test_sweep():
    for a in np.linspace(0,pi/3,61):
        parts = [m for _,m in pivot(a)]
        assert parts[0].bounds[0,1]>-2.6
        for j in (2,6):
            shaft,ring,tip,key = parts[j:j+4]
            # Inscribed radius, not vertex radius, limits a rotating journal.
            assert np.linalg.norm(shaft.vertices[:,1:],axis=1).max()<.242*np.cos(pi/48)
            assert np.allclose(ring.bounds[:,1:], [[-.5,-.5],[.5,.5]])
            assert abs(key.vertices[:,0]).min()>abs(ring.vertices[:,0]).max()
            assert np.linalg.norm(tip.vertices[:,1:],axis=1).max()<.24
    with pytest.raises(ValueError):
        next(pivot(1.1))


def test_ascent():
    assert builder('kurama_hi') is members
    c = Counter(r for r,_ in members())
    assert c['ridge']==15 and c['cedar']==14 and c['tread']==140
    assert c['yoke']==c['linch']==28 and c['kusabi']==180 and c['kawara']==47628
