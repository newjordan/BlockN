from collections import Counter
from math import pi, cos, sqrt
import numpy as np
import pytest
from core.architecture.matsue_ogi import fan, RISE
from core.architecture.timber_monuments import builder


def fit(parts):
    shaft,key,*leaves = parts
    a = shaft.bounds.mean(0)[::2]
    assert np.allclose(key.bounds.mean(0)[::2],a)
    assert np.allclose(key.bounds[:,1],np.unique(shaft.vertices[:,1])[1:3])
    for i,m in enumerate(leaves):
        assert np.allclose(m.bounds[:,1],np.array([i,i+1])*RISE)
        v = m.vertices[:,::2]-a
        eye = v[np.linalg.norm(v,axis=1)<.5]
        assert len(eye)==16 and np.allclose(np.linalg.norm(eye,axis=1),.38)


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(11))
def test_damage(part,axis):
    parts = [m for _,m in fan()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_sweep():
    for f in np.linspace(0,1,41):
        parts = [m for _,m in fan(f)]
        fit(parts)
        assert max(np.linalg.norm(parts[0].vertices[:,::2],axis=1)) < .38*cos(pi/8)
        tips = []
        for m in parts[2:]:
            v = m.vertices[:,::2]
            tips.append(v[np.linalg.norm(v,axis=1)>=12.99].mean(0))
        x,z = np.array(tips).T
        np.testing.assert_allclose(np.arctan2(z,x),np.arange(-4,5)*pi/18*f,atol=1e-10)
    shaft,key = parts[:2]
    w = .32*(sqrt(2)-1)
    assert shaft.volume+key.volume==pytest.approx(8*.32*w*3.02+2*w*.18*(2.2-.64))


def test_palace():
    c = Counter(r for r,_ in builder('matsue_ogi')())
    assert c['leaf']+c['ochre']==54 and c['seat']==c['key']==6
    assert c['stave']==4608 and c['board']==1920 and c['lamp']==384
