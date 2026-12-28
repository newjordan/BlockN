from collections import Counter
import numpy as np
import pytest
from core.architecture.toyama_glass import shutter
from core.architecture.timber_monuments import builder


def check(parts):
    for h,a,b in [(1,*parts[:2]),(7,*parts[2:4])]:
        for s,m in [(-1,a),(1,b)]:
            assert m.is_volume and np.allclose(m.bounds.mean(0),[0,h,s*.325])
            assert m.volume==pytest.approx((1.3**2-16*np.sin(np.pi/16)*(.21**2*.66+.34**2*.34))/2)
    shaft = parts[4]
    assert shaft.is_volume and np.allclose(shaft.bounds.mean(0),[0,4,0])
    for h in (1,7):
        x,y,z = shaft.vertices.T
        flange = y[(np.hypot(x,z)>.3)&(abs(y-h)<.5)]
        assert np.allclose([min(flange),max(flange)],[h-.17,h+.15])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(part,delta):
    parts = [m for _,m in shutter(0)]
    check(parts)
    parts[part].apply_translation(delta)
    with pytest.raises(AssertionError):
        check(parts)


def test_swing():
    for t in np.linspace(0,np.pi/2,49):
        parts = [m for _,m in shutter(t)]
        check(parts)
        assert .34*np.cos(np.pi/32)>.32 and .21*np.cos(np.pi/32)>.19
        leaf = np.vstack([m.vertices for m in parts[5:]])
        assert leaf[:,1].min()>1.5 and leaf[:,1].max()<6.5 and leaf[:,2].min()>-.65
        assert np.allclose(parts[20].bounds.mean(0),[4.055*np.cos(t),4,4.055*np.sin(t)])


def test_court():
    c = Counter(r for r,_ in builder('toyama_glass')())
    assert c['pintle']==9 and c['socket']==36 and c['hashira']==90 and c['kusabi']==180
    assert c['taruki']==13680 and c['kawara']==27360 and c['copper']==144
