from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.norberg import cam, lift, stamp, members


def seated(parts):
    shaft,tooth,bottom,top = parts.values()
    # Transformed mortise and tenon corners must coincide, including the hidden seam.
    def has(m,p):
        return np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,y,z in product((-.2,.2),(-.5,.5),(-.14,.14)):
        assert has(shaft,[x,y,z]) and has(tooth,[x,y,z])
    for x,z in product((-.1,.1),(-.44,.44)):
        assert has(top,[x,-.5,z]) and has(bottom,[x,-.72,z])
        for key in top,bottom:
            assert has(key,[x,-.61+.15*z,z])


@pytest.mark.parametrize('role,axis,d',list(product(['arbor','lifter','drive','backer'],range(3),[-.012,.012])))
def test_displacement(role,axis,d):
    parts = dict(cam())
    seated(parts)
    parts[role].apply_translation(np.eye(3)[axis]*d)
    with pytest.raises(AssertionError):
        seated(parts)


def test_cut_balance():
    shaft,tooth,a,b = dict(cam()).values()
    assert shaft.volume == pytest.approx(1.6-.4*.28)
    assert tooth.volume == pytest.approx(.4*.28*1.41+.64*.4*1.15-.2*.22*.28)
    assert a.volume+b.volume == pytest.approx(.2*.22*.88)


def test_contact_cycle():
    heights = []
    for theta in np.linspace(0,2*np.pi,181):
        p = dict(stamp(theta))
        # Independently clip the actual rotated mesh at the tappet nose.
        m = p['lifter']
        a,b = m.vertices[m.edges].transpose(1,0,2)
        hit = (a[:,2]<.76) & (b[:,2]>.76)
        a,b = a[hit],b[hit]
        ys = a[:,1]+(.76-a[:,2])*(b[:,1]-a[:,1])/(b[:,2]-a[:,2])
        top = max([1,*ys,*m.vertices[m.vertices[:,2]>=.76,1]])
        assert p['tappet'].bounds[0,1] == pytest.approx(top)
        assert p['shoe'].bounds[0,1]-p['die'].bounds[1,1] == pytest.approx(top-1)
        heights.append(lift(theta))
    assert min(heights)==0 and .46<max(heights)<.49


def test_works():
    counts = Counter(role for role,_ in members())
    assert counts['mast']==156 and counts['bearing']==39
    assert counts['ram']==counts['drive']==counts['backer']==108
    assert counts['kawara']==11718 and counts['tread']==60
