from collections import Counter
from math import pi, cos, sqrt
import numpy as np
import pytest
from core.architecture.barsana_chime import cradle
from core.architecture.timber_monuments import builder


def fit(parts):
    for i,z in [(0,-2.6),(5,2.6)]:
        horn,lid,low,high,pin = parts[i:i+5]
        for m in (horn,lid):
            r = np.linalg.norm(m.vertices[:,:2],axis=1)
            assert r.min()==pytest.approx(.24)
            assert np.count_nonzero(np.isclose(r,.24))==20
            assert np.allclose(m.bounds[:,2], [z-.4,z+.4])
        for key in (low,high):
            assert np.allclose(key.bounds[:,[0,2]],[[-1.14,z-.16],[1.14,z+.16]])
        assert low.bounds[0,1]==pytest.approx(lid.bounds[1,1])
        assert high.bounds[1,1]==pytest.approx(.7)
        assert np.allclose(pin.bounds.mean(0),[0,0,z])


@pytest.mark.parametrize('part',range(10))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    pieces = [m for _,m in cradle(.5)]
    fit(pieces)
    pieces[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(pieces)


def test_swing():
    with pytest.raises(ValueError):
        list(cradle(.8))
    for angle in np.linspace(-pi/4,pi/4,51):
        parts = [m for _,m in cradle(angle)]
        fit(parts)
        assert all(m.is_volume for m in parts)
        assert np.linalg.norm(parts[4].vertices[:,:2],axis=1).max()<.24*cos(pi/8)
        for m in parts[10:]:
            assert m.bounds[0,1]>-4.76 and abs(m.vertices[:,2]).max()<=2
    # Entire horn blank minus octagon, over-lid air and projecting key ends.
    expected = 1.84*1.54*.8-2*sqrt(2)*.24**2*.8-1.2*.42*.8+ (2.28-.64)*.18*.32
    assert sum(m.volume for m in parts[:4])==pytest.approx(expected)


def test_court():
    c = Counter(role for role,_ in builder('barsana_chime')())
    assert c['bronze']==c['yoke']==8 and c['horn']==c['lid']==16
    assert c['feather']==32 and c['mast']==4 and c['slate']==7040
