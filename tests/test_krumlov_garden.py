from collections import Counter
from math import tau, cos
import numpy as np
import pytest
from core.architecture.krumlov_garden import slipper, RADII, rotation
from core.architecture.timber_monuments import builder


def fit(parts):
    shoe,saddle,key = parts
    assert np.allclose(shoe.bounds.mean(0)[::2],0)
    assert np.isclose(shoe.bounds[0,1],.44)
    for m in parts:
        x,y,z = m.vertices.T
        slot = (y>1.8)&(y<2)
        assert slot.any() and np.allclose(y[slot],1.9+.055*x[slot])
        assert np.allclose(m.bounds.mean(0)[::2],0)
    assert saddle.bounds[0,1]==1.52 and key.bounds[0,1]==1.7


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in slipper()]
    fit(parts)
    parts[part].apply_translation(.06*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_undercut():
    parts = [m for _,m in slipper()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        1.2*(1.72*2.06-.52*.32-1.02*.44)+.6*.2*.2)
    x,y,z = parts[0].vertices.T
    for r in RADII:
        for a in np.linspace(0,tau,121):
            p = parts[0].vertices+[r,0,0]
            rho = np.linalg.norm((p@np.array(rotation(a))[:3,:3].T)[:,::2],axis=1)
            for wall,rail in ((.51,.45),(.26,.2)):
                assert max(rho[x==-wall])<(r-rail)*cos(tau/720)
                assert r+wall>r+rail
            assert min(rho[x==.26])<(r+.45)*cos(tau/720)
            assert max(rho[x==-.26])>r-.45


def test_theatre():
    c = Counter(role for role,_ in builder('krumlov_garden')())
    assert c['shoe']==c['key']==c['saddle']==90
    assert c['pole']==30 and c['glass']==1200 and c['track']==720
    assert c['tier']==400 and c['copper']==13040
