from collections import Counter
import numpy as np
import pytest
from core.architecture.fasilides import fan, vault, R, STEP
from core.architecture.timber_monuments import builder


def eye(m,y,z):
    return np.isclose(np.hypot(m.vertices[:,1]-y,m.vertices[:,2]-z),.064).sum()==96


def fit(p):
    if not np.allclose(p[0].bounds.mean(0),0):
        return False
    for m,x in zip(p[1:], [i*.212 for i in range(-4,5)]+[-1.09,1.09]+[1.09,1.28]*4):
        if not np.isclose(m.bounds.mean(0)[0],x):
            return False
    if not all(eye(m,0,0) for m in p[1:12]):
        return False
    for i in range(9):
        a = (i-4)*STEP
        for m in [p[1+i],*p[max(12,11+i):13+i]]:
            if not eye(m,R*np.cos(a),R*np.sin(a)):
                return False
    return True


@pytest.mark.parametrize('index',range(20))
@pytest.mark.parametrize('axis',np.eye(3))
def test_damage(index,axis):
    p = [m for _,m in fan()]
    assert fit(p)
    p[index].apply_translation(.021*axis)
    assert not fit(p)


def test_fold():
    for a in np.linspace(0,1,41):
        parts = [m for _,m in fan(a)]
        assert len(parts)==(20 if a==1 else 12)
        leaves = parts[1:10]
        for i,m in enumerate(leaves):
            angle = (i-4)*STEP*a
            assert m.is_volume and eye(m,0,0) and eye(m,R*np.cos(angle),R*np.sin(angle))
            if i:
                assert m.bounds[0,0]-leaves[i-1].bounds[1,0]>.011


def test_avenue():
    keys = [m for r,m in vault() if r=='key']
    for i,k in enumerate(keys):
        _,y,z = k.bounds.mean(0)
        assert eye(list(fan())[1+i][1],y-7,z)
        assert np.allclose(k.bounds[:,0],[-27,27])
    c = Counter(r for r,_ in builder('fasilides')())
    assert c['key']==9 and c['leaf']==81 and c['lock']==72
    assert sum(v for r,v in c.items() if r.endswith('cloth'))==8640
