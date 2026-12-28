from collections import Counter
from math import cos, sin, pi
import numpy as np
import pytest
from core.architecture.timber_monuments import builder
from core.architecture.wakasa import gate, STOPS


def fitted(parts,a):
    centers = dict(port=(0,0,-1.1),starboard=(0,0,1.1),axle=(0,0,0),barrel=(0,0,0),
                   left=(-1.61,.1,-.78),right=(-1.61,.1,.78),lip=(-1.61,-.22,0),
                   handle=(1,0,-.7),latch=(2,0,-.7),key=(2,0,-.94))
    for name in ('left','right','lip','handle','latch','key'):
        x,y,z = centers[name]
        centers[name] = (x*cos(a)-y*sin(a),y*cos(a)+x*sin(a),z)
    for i,b in enumerate(STOPS):
        centers['stop'+str(i)] = (2*cos(b),2*sin(b),-1.1)
    return all(np.allclose(m.center_mass,centers[name]) for name,m in parts.items())


@pytest.mark.parametrize('role',[role for role,m in gate(0)])
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_displaced(role,shift):
    parts = dict(gate(.4))
    assert fitted(parts,.4)
    parts[role].apply_translation(shift)
    assert not fitted(parts,.4)


def test_lock():
    with pytest.raises(ValueError):
        dict(gate(.2))
    for a in STOPS:
        parts = dict(gate(a))
        assert fitted(parts,a) and all(m.is_volume for m in parts.values())
        for pin,eyes in [('key',['latch','stop'+str(STOPS.index(a))]),('axle',['port','barrel','starboard'])]:
            shaft = parts[pin]
            for name in eyes:
                m = parts[name]
                r = np.linalg.norm(m.vertices[:,:2]-shaft.center_mass[:2],axis=1)
                assert np.isclose(r.min(),.12) and r.min()*cos(pi/24)>.118
                assert shaft.bounds[0,2]<m.bounds[0,2]<m.bounds[1,2]<shaft.bounds[1,2]
    for a in np.linspace(-.4,.4,41):
        parts = dict(gate(a,locked=False))
        assert 'key' not in parts and fitted(parts,a)
        for name in ('handle','latch','left','right','lip','barrel'):
            assert abs(parts[name].vertices[:,2]).max()<.92
            assert parts[name].bounds[0,1]>-2


def test_shrine():
    counts = Counter(role for role,m in builder('wakasa')())
    assert counts['key']==counts['axle']==55 and counts['seat']==110
    assert counts['reed']==1760 and counts['weft']==1650
    assert counts['kusabi']==380 and counts['gilt']==9
    assert counts['kawara']>19000
