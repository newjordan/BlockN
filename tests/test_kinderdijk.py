from collections import Counter
from math import tau, sin
import numpy as np
import pytest
from core.architecture.kinderdijk import curb, roller, bearing, PITCH, TAPER
from core.architecture.timber_monuments import builder


def fits(parts):
    for s, (left,right) in zip((-1,1),(parts[:2],parts[2:4])):
        shared = {tuple(p) for p in left.vertices.round(6)} & {tuple(p) for p in right.vertices.round(6)}
        if len(shared)<8:
            return False
        for m in (left,right):
            r = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
            if not np.allclose(np.abs(r-5),.6):
                return False
            if not np.allclose((m.vertices[:,1]-24)*s, np.round(((m.vertices[:,1]-24)*s-TAPER*r)/(1-TAPER*r)*2)/2*(1-TAPER*r)+TAPER*r):
                return False
    v = parts[-1].vertices
    return np.allclose(v.mean(0),[5,24,0])


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,delta):
    parts = [curb(i,s) for s in (-1,1) for i in (-1,0)]+[roller(0)]
    assert fits(parts)
    parts[index].apply_translation(delta)
    assert not fits(parts)


def test_scarf_and_roll():
    for i in range(24):
        for s in (-1,1):
            m = curb(i,s)
            # Triangular facets at the two radii bound the ideal annular wedge.
            area = 8*sin(PITCH/8)*(5.6**2-4.4**2)/2
            assert abs(m.volume/area-(1-5.024*TAPER))<.001
    for yaw in np.linspace(0,tau,37):
        m = next(m for role,m in bearing(yaw) if role=='cone')
        a = PITCH/8+yaw/2
        x,y,z = m.vertices.T
        radial = x*np.cos(a)+z*np.sin(a)
        tangent = z*np.cos(a)-x*np.sin(a)
        rho = np.hypot(y-24,tangent)
        assert np.count_nonzero(rho<1e-8)==2  # cylinder end centres
        assert np.allclose(rho[rho>1e-8],TAPER*radial[rho>1e-8])
        assert np.allclose([radial.min(),radial.max()],[4.55,5.45])
        assert np.allclose([min((y-24)/radial),max((y-24)/radial)],[-TAPER,TAPER],atol=.0012)


def test_palace():
    c = Counter(r for r,m in builder('kinderdijk')())
    assert c['mast']==576 and c['stock']==36 and c['shaft']==9
    assert c['cone']==216 and c['lap']==c['runner']==108
    assert c['kawara']==9216 and c['reed']==14400
