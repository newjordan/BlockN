from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kanazawa_kaga import fulcrum, hammer, members
from core.architecture.timber_monuments import builder


def fit(parts):
    fork,left,right = parts
    for s,m in [(1,right),(-1,left)]:
        for y,z in product((0,.49),(-.45,.45)):
            assert np.linalg.norm(fork.vertices-[s*.52+.1*z,y,z],axis=1).min()<1e-9
        for y,z in product((0,.49),(-.63,.63)):
            for x in (s*.52+.1*z,s*(.05+.65*y)):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9


def test_recovery():
    parts = [m for _,m in fulcrum()]
    fit(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    fork,a,b = parts
    void = .49*(.1+.65*.49)*.9
    assert fork.volume+(a.volume+b.volume)*.9/1.26+void==pytest.approx(1.58*2.49*.9)


@pytest.mark.parametrize('i,axis',list(product(range(3),repeat=2)))
def test_damage(i,axis):
    parts = [m for _,m in fulcrum()]
    parts[i].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts)


def test_wrong_drive():
    with pytest.raises(AssertionError):
        fit([m for _,m in fulcrum(-.1)])


@pytest.mark.parametrize('angle',np.linspace(0,.21,22))
def test_strike(angle):
    blade,lever,head = [m for _,m in hammer(angle)]
    x,y,z = blade.vertices.T
    assert y.min()==pytest.approx(0) and np.all(abs(x)<=.05+.65*y+1e-9)
    assert np.min(np.linalg.norm(blade.vertices-[-.05,0,.33],axis=1))<1e-9
    # Restrict lever clearance to the fork footprint by its lower edge line.
    assert .8/np.cos(angle)-.74*np.tan(angle)>.49
    assert head.bounds[0,0]>.79
    assert head.bounds[0,1]+.5==pytest.approx(2.71*np.sin(angle)+.5*(1-np.cos(angle)))


def test_palace():
    assert builder('kanazawa_kaga') is members
    n = Counter(role for role,_ in members())
    assert n['fork']==n['mallet']==63 and n['liner']==126
    assert n['hashira']==168 and n['rafter']==3136
    assert n['jade']+n['indigo']==18144
