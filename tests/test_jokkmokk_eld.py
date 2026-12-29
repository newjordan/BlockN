from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.jokkmokk_eld import crossing, RADII, tent, turn, T
from core.architecture.timber_monuments import builder


def check(parts,j,w):
    r,t = RADII[j:j+2]
    L = .94*T*(t-.4)/(1+2*w)
    for i,m in enumerate(parts):
        x,y,z = m.vertices.T
        x,y = x/L,(y-6*j-3.5)/2.5
        depth = z-(r+t)/2-(t-r)*y/2
        if i<2:
            a,b = (y+x)/2,(y-x)/2
            assert np.allclose(abs((b,a)[i]),w)
            shoulder = np.isclose(depth,0) & (abs(y)<.6)
            assert shoulder.sum()==4
            assert np.allclose(abs((a,b)[i][shoulder]),w)
            assert np.allclose(abs(depth[~np.isclose(depth,0)]),.24)
            assert np.allclose(abs(y[abs(y)>.6]),1)
        else:
            assert np.allclose([x.min(),x.max()],[-.085,-.025] if i==2 else [.025,.085])
            assert np.isclose(abs(depth).min(),.24)
            assert np.isclose(abs(y).min(),2*w+.085)


@pytest.mark.parametrize('w',[.1,.14,.18])
def test_lap(w):
    for j in range(7):
        parts = [m for _,m in crossing(j,w)]
        check(parts,j,w)
        assert all(m.is_volume and m.body_count==1 for m in parts)
        L = .94*T*(RADII[j+1]-.4)/(1+2*w)
        # Two uncut parallelograms less one shared intersection prism.
        assert sum(m.volume for m in parts[:2])==pytest.approx(5*L*.48*(8*w-4*w*w))


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_slip(part,axis):
    parts = [m for _,m in crossing(3)]
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts,3,.14)


def test_closed_belts():
    for role,m in tent(1):
        if role=='belt':
            distance = np.linalg.norm(m.vertices[:,None]-turn(m.copy(),1).vertices,axis=2)
            assert (distance<1e-7).sum()==4


def test_house():
    c = Counter(role for role,_ in builder('jokkmokk_eld')())
    assert c['sun']==c['moon']==246 and c['hide']==492
    assert c['seat']==2520 and c['tread']==126 and c['belt']==288
