from collections import Counter
from math import pi, tan
import numpy as np
import pytest
from trimesh.transformations import rotation_matrix
from core.architecture.tsugaru import crossing, vault
from core.architecture.timber_monuments import builder


def seated(parts):
    low,high,pin = parts
    for m,y in [(low,0),(high,.18)]:
        v = m.vertices[[6,8,9,11,18,20,21,23]]
        if not np.allclose([v.min(0),v.max(0)], [[-.05,y,-.05],[.05,y+.18,.05]]):
            return False
        if not np.allclose(abs(v[:,[0,2]]),.05):
            return False
    return np.allclose(pin.bounds,[[-.05,-.08,-.05],[.05,.42,.05]])


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,axis):
    p = [m for _,m in crossing(1/tan(pi/30))]
    assert seated(p)
    p[i].apply_translation(.025*axis)
    assert not seated(p)


@pytest.mark.parametrize('n',[11,15])
def test_mitres(n):
    r = 1/tan(pi/(2*n))
    for (role,m),s in zip(crossing(r),[1,-1]):
        assert m.is_volume and m.euler_number==0
        h = .09 if s==1 else .27
        assert m.volume==pytest.approx(.18*(.8*(1+h/r)-.01))
        m.apply_translation([0,r,0])
        other = m.copy().apply_transform(rotation_matrix(-pi/n,[0,0,1])).apply_translation([0,0,1.6*s])
        distances = np.linalg.norm(m.vertices[:,None]-other.vertices,axis=2)
        assert (distances.min(1)<1e-8).sum()==4
    arches = [m for role,m in vault(n) if role=='arch'][::9]
    for a,b in zip(arches,arches[1:]):
        assert (np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(1)<1e-8).sum()==4
    for m in (arches[0],arches[-1]):
        assert np.isclose(m.vertices[:,1],0).sum()==4


def test_palace():
    c = Counter(role for role,_ in builder('tsugaru')())
    assert c['peg']==c['rising']==c['falling']==1147
    assert c['arch']==333 and c['rim']==74 and c['kusabi']==132
    assert c['snow']+c['indigo']+c['flame']+c['amber']==4589
