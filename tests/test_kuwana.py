from collections import Counter
import numpy as np
import pytest
from core.architecture.kuwana import gates, ANGLE, REACH, bearing
from core.architecture.timber_monuments import builder


def fitted(parts):
    for m,r in zip(parts,[.245,.24]):
        x,y,z = m.vertices.T
        if np.isclose(np.hypot(x,z),r).sum()!=96 or not np.allclose(m.bounds[:,1],[-.5,0]):
            return False
    return True


@pytest.mark.parametrize('index',[0,1])
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,shift):
    parts = [m for _,m in bearing()]
    assert fitted(parts)
    parts[index].apply_translation(shift)
    assert not fitted(parts)


def test_sweep():
    for a in np.linspace(ANGLE,np.pi/2,33):
        parts = list(gates(a))
        tips = [m.vertices for r,m in parts if r=='mitre']
        if a==ANGLE:
            assert np.isclose(tips[0][:,0],0).sum()==4
            assert np.linalg.norm(tips[0][:,None]-tips[1],axis=2).min(axis=1).round(7).tolist().count(0)==4
        else:
            assert tips[0][:,0].max()<0<tips[1][:,0].min()
        for i,(r,m) in enumerate(parts):
            s = 1 if i<len(parts)//2 else -1
            assert (s*m.vertices[:,0]).min()>=-11-1e-8
            if r=='journal':
                assert np.allclose(m.bounds.mean(0)[[0,2]],[-s*REACH,0])
        if a==np.pi/2:
            assert min(abs(m.vertices[:,0]).min() for _,m in parts)>9.6
    with pytest.raises(ValueError):
        list(gates(0))


def test_castle():
    counts = Counter(r for r,m in builder('kuwana')())
    assert counts['heel']==counts['mitre']==8
    assert counts['journal']==counts['shoe']==16
    assert counts['plank']==256 and counts['board']==1056
    assert counts['ridge']==9 and counts['kawara']>18000
