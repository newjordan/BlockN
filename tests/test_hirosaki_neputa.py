from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hirosaki_neputa import comb, members, TEETH
from core.architecture.timber_monuments import builder


def fit(parts):
    bed,pin = parts['bed'][0],parts['pin'][0]
    assert np.allclose(pin.bounds,[[-.068,-.068,-.97],[.068,.068,.97]])
    for tooth,z in zip(parts['tooth'],TEETH,strict=True):
        for corner in product([-.1,.1],[-.64,-.43],[z-.018,z+.018]):
            for mesh in (bed,tooth):
                assert np.linalg.norm(mesh.vertices-corner,axis=1).min()<1e-9
    for role,start,d in [('rib',-.8,.03),('tooth',-.85,.018)]:
        for i,m in enumerate(parts[role]):
            assert np.allclose(m.bounds[:,2],start+.1*i+np.array([-d,d]))
            r = np.linalg.norm(m.vertices[:,:2],axis=1)
            assert np.count_nonzero(np.isclose(r,.075))==16 and min(r)>.07499


def assembly(t):
    parts = {}
    for role,m in comb(t):
        parts.setdefault(role,[]).append(m)
    return parts


@pytest.mark.parametrize('t',np.linspace(0,1,21))
def test_spread(t):
    p = assembly(t)
    fit(p)
    assert .068<.075*np.cos(np.pi/8)
    for i,m in enumerate(p['rib']):
        tip = m.vertices[np.linalg.norm(m.vertices[:,:2],axis=1)>8].mean(0)
        assert np.arctan2(tip[0],tip[1])==pytest.approx((i-8)*.14*t)
        assert m.bounds[0,1]>-.43
        assert m.bounds[1,2]+.002<=p['tooth'][i+1].bounds[0,2]+1e-10


@pytest.mark.parametrize('role,k',list(product(['bed','pin','tooth','rib'],range(3))))
def test_damage(role,k):
    parts = assembly(1)
    parts[role][-1].apply_translation(.013*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    p = assembly(1)
    bore = 2*np.sqrt(2)*.075**2
    assert p['bed'][0].volume==pytest.approx(.54*.35*1.84-18*.2*.21*.036)
    assert p['tooth'][0].volume==pytest.approx((.36*.61+.2*.21-bore)*.036)
    assert p['rib'][0].volume==pytest.approx((.36*9.18-bore)*.06)
    assert all(m.is_volume for group in p.values() for m in group)


def test_courts():
    assert builder('hirosaki_neputa') is members
    c = Counter(r for r,_ in members())
    assert c['wheel']==140 and c['pin']==35
    assert c['rib']==595 and c['tooth']==630
    assert c['hashira']==112 and c['kawara']==18480
