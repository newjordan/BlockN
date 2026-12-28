from collections import Counter, defaultdict
import numpy as np
import pytest
from core.architecture import noroshi, timber_monuments


def assembly(angle):
    p = defaultdict(list)
    for role,m in noroshi.beacon(angle):
        p[role].append(m)
    return p


def check(p):
    assert len(p['clamp'])==len(p['horn'])==4
    for i,s in enumerate((-1,1)):
        pin,b,cap,stem = (p[k][i] for k in ('trunnion','pillow','keeper','stem'))
        assert np.allclose(pin.centroid,[s*2.16,0,0])
        assert np.allclose(b.centroid,[2.4*s,0,0])
        radius = lambda m: np.linalg.norm(m.vertices[:,1:],axis=1)
        assert np.isclose(radius(b).min()-radius(pin).max(),.005)
        assert np.isclose(stem.bounds[1,1],b.bounds[0,1])
        assert np.isclose(cap.bounds[0,1],b.bounds[1,1])
        lo,hi = p['clamp'][2*i:2*i+2]
        assert np.isclose(lo.bounds[0,1],cap.bounds[1,1])
        assert np.allclose(lo.bounds[:,2],[-1,1])
        for horn in p['horn'][2*i:2*i+2]:
            for z in horn.bounds[:,2]:
                for x in lo.bounds[:,0]:
                    for y in (lo.bounds[0,1],hi.bounds[1,1]):
                        assert np.linalg.norm(horn.vertices-[x,y,z],axis=1).min()<1e-7
        for v in lo.vertices[lo.vertices[:,1]>.701]:
            assert np.linalg.norm(hi.vertices-v,axis=1).min()<1e-7


@pytest.mark.parametrize('index',range(-3,4))
def test_tilt(index):
    a = index*np.pi/10
    p = assembly(a)
    check(p)
    assert np.allclose(p['pan'][0].centroid,[0,-1.38*np.cos(a),-1.38*np.sin(a)])
    assert all(abs(m.vertices[:,0]).max()<2.1 and m.bounds[0,1]>-3
               for role in ('pan','band','ironrib') for m in p[role])


@pytest.mark.parametrize('fault',['missing','clamp','horn','keeper','pillow','trunnion','stem'])
def test_damage(fault):
    p = assembly(.4)
    if fault=='missing':
        p['clamp'].pop()
    else:
        p[fault][-1].apply_translation([0,.2,.25])
    with pytest.raises(AssertionError):
        check(p)


def test_ridge():
    c = Counter(k for k,m in timber_monuments.builder('noroshi')())
    assert c['kurin']==18 and c['shinbashira']==2
    assert c['ironrib']==168 and c['clamp']==28 and c['strut']==240


def test_export_owns_each_member():
    # Export rebases every yielded mesh immediately. Braces must stay paired.
    for role,m in noroshi.watch(3,0):
        if role=='strut':
            assert m.bounds[0,1]>.5
            assert np.isclose(max(abs(m.centroid[[0,2]])),3,atol=.11)
        m.apply_translation(-m.vertices[0].copy())
