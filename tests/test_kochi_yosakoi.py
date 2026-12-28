from collections import Counter
import numpy as np
import pytest
from core.architecture.kochi_yosakoi import naruko, bay
from core.architecture.timber_monuments import builder


def audit(parts):
    pin = parts['pin']
    assert np.allclose(pin.bounds.mean(0),0)
    for role,x in [('hub',0),('leftCap',-.88),('leftBed',-.88),('rightCap',.88),('rightBed',.88)]:
        m = parts[role]
        assert m.is_volume and np.isclose(m.bounds.mean(0)[0],x)
        radii = np.linalg.norm(m.vertices[:,1:],axis=1)
        assert np.isclose(radii,.205).sum()==(64 if role=='hub' else 34)
        assert min(radii)*np.cos(np.pi/32)>.2
    hub,blade,hammer = [parts[k] for k in ('hub','tongue','hammer')]
    axis = blade.bounds.mean(0)/1.68
    assert np.isclose(np.linalg.norm(axis),1)
    for m,a,b in [(hub,-.36,.36),(blade,.36,3),(hammer,3,3.38)]:
        p = m.vertices@axis
        assert np.allclose([min(p),max(p)],[a,b])
        assert np.allclose(m.bounds.mean(0),axis*(a+b)/2)
    assert hammer.bounds[1,2]<=parts['anvil'].bounds[0,2]+1e-10


@pytest.mark.parametrize('role','pin leftCap leftBed rightCap rightBed hub tongue hammer'.split())
@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('sign',[-1,1])
def test_damage(role,axis,sign):
    parts = dict(naruko(.42))
    parts[role].apply_translation(sign*.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts)


def test_swing():
    for a in np.linspace(0,np.pi/3,61):
        audit(dict(naruko(a)))
    p = dict(naruko(0))
    assert p['hammer'].bounds[1,2]==pytest.approx(p['anvil'].bounds[0,2])
    bore = 16*.205**2*np.sin(np.pi/16)
    assert p['leftBed'].volume+p['leftCap'].volume==pytest.approx(.4*(.72**2-bore))


def test_banks():
    counts = Counter(r for r,m in builder('kochi_yosakoi')())
    assert counts['pin']==counts['tie']==66
    assert counts['hashira']==counts['masu']==198
    assert counts['kawara']==36864 and counts['taruki']==9216
    assert counts['mat']+counts['indigo']==2560
    previous = None
    for x in range(-96,96,6):
        ridge = next(m for r,m in bay(x) if r=='ridge')
        if previous is not None:
            assert np.allclose(previous,ridge.vertices[:4])
        previous = ridge.vertices[4:]
