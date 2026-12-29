from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chichibu_age import carriage, lift, rise, STOPS
from core.architecture.timber_monuments import builder


def fit(parts):
    bed,left,right,*ends = parts
    for side in range(2):
        near,far,pin,key = ends[4*side:4*side+4]
        assert np.allclose(key.bounds[:,2],[-1.1,1.1])
        assert np.allclose(pin.bounds[:,2],[-.76,.76])
        for m,z in zip([left,near,far,right],[(-.86,-.62),(-.62,-.36),(.36,.62),(.62,.86)]):
            assert m.bounds[0,1]==pytest.approx(bed.bounds[1,1])
            for p in product(*key.bounds[:,:2].T,z):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
            if m is near or m is far:
                for p in product(*pin.bounds[:,:2].T,z):
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    assert np.allclose(bed.bounds,[[-6.8,-1.3,-.9],[6.8,-1,.9]])


@pytest.mark.parametrize('part,axis',list(product(range(11),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in carriage(4)]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_motion():
    for a in STOPS:
        fit([m for _,m in carriage(a)])
    for a in np.linspace(3,5.7,49):
        parts = list(lift(a,False))
        assert not any(r=='key' for r,_ in parts)
        pivot,up,down = [m for _,m in parts[-3:]]
        assert all(m.is_volume for m in (pivot,up,down))
        for arm in (up,down):
            assert arm.volume==pytest.approx((12.68*.64-3*.32**2)*.36)
            contacts = []
            for role,pin in parts:
                if role in ('journal','pivot'):
                    d = np.linalg.norm(arm.vertices[:,:2]-pin.bounds.mean(0)[:2],axis=1)
                    contacts.append(np.isclose(d,.16*2**.5).sum())
            assert sorted(contacts)==[0,0,8,8,8]
        assert pivot.bounds.mean(0)[1]==pytest.approx(rise(a)/2)
    for a in (2.9,4.2,6):
        with pytest.raises(ValueError):
            list(lift(a))


def test_palace():
    c = Counter(r for r,_ in builder('chichibu_age')())
    assert c['pivot']==21 and c['scissor']==42 and c['shoe']==168 and c['key']==84
    assert c['amber']+c['flame']==1736 and c['kawara']==22400
