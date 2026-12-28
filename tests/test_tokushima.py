from collections import Counter
import numpy as np
import pytest
from core.architecture.timber_monuments import builder
from core.architecture.tokushima import scissors, bay


def seated(parts):
    pin = parts[2].bounds.mean(0)
    for m,s in zip(parts,(-1,1)):
        v = m.vertices-pin
        eye = v[np.isclose(np.linalg.norm(v[:,1:],axis=1),.016)]
        if len(eye)!=96 or not np.allclose(eye.mean(0),[s*.031,0,0]):
            return False
    return True


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in scissors()]
    assert seated(parts)
    parts[i].apply_translation(.01*d)
    assert not seated(parts)


def test_fold():
    assert .0155 < .016*np.cos(np.pi/48)
    for a in np.linspace(0,.68,69):
        parts = [m for _,m in scissors(a)]
        assert seated(parts) and all(m.is_volume for m in parts)
        left,right,pin = [m.bounds for m in parts]
        assert pin[0,0]<left[0,0]<left[1,0]<right[0,0]<right[1,0]<pin[1,0]
        assert np.allclose(left[:,1],right[:,1]) and abs(left[0,1])<1e-8
    with pytest.raises(ValueError):
        list(scissors(.69))


def test_bearing():
    legs = []
    for role,m in bay(0):
        if role in ('leg','leaf'):
            legs.append(m)
        if role=='seat':
            assert len(legs)==4
            for leg in legs:
                assert np.isclose(leg.bounds[1,1],m.bounds[0,1])
                assert np.all(leg.bounds[:,2]>=m.bounds[0,2])
                assert np.all(leg.bounds[:,2]<=m.bounds[1,2])
            legs.clear()


def test_fans():
    c = Counter(role for role,_ in builder('tokushima')())
    assert c['seat']==180 and c['axle']==360 and c['step']==120
    assert c['rib']==c['kawara']==6240 and c['arm']==312
    assert c['lantern']+c['paper']==260


def test_walkways():
    c = 0
    for role,m in builder('tokushima')():
        if role=='bridge':
            assert np.isclose(abs(m.vertices[:,2]).min(),4)
            assert np.isclose(m.bounds[1,1],1)
            c += 1
    assert c==8
