from collections import Counter
import numpy as np
import pytest
from core.architecture.ayutthaya import cradle
from core.architecture.timber_monuments import builder


def seated(parts):
    left,right,oar,blade,pin,head = parts
    axis = pin.bounds.mean(0)[1:]
    if not np.allclose(head.bounds.mean(0)[1:],axis) or not np.isclose(head.bounds[1,0],pin.bounds[0,0]):
        return False
    for m,x in zip((left,right,oar),(-.17,.17,0)):
        if not np.isclose(m.bounds.mean(0)[0],pin.bounds[0,0]+.24+x):
            return False
        if np.isclose(np.linalg.norm(m.vertices[:,1:]-axis,axis=1),.064).sum()!=96:
            return False
    def shoulder(m):
        v = m.vertices
        points = v[np.isclose(np.linalg.norm(v[:,1:]-axis,axis=1),np.hypot(3.5,.16 if m is oar else .065))]
        return points.mean(0) if len(points)==4 else None
    a,b = shoulder(oar),shoulder(blade)
    return a is not None and b is not None and np.allclose(a,b)


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in cradle(.48)]
    assert seated(parts)
    parts[i].apply_translation(.02*d)
    assert not seated(parts)


def test_row():
    hole = 24*.064**2*np.sin(np.pi/24)
    assert .062<.064*np.cos(np.pi/48)
    for a in np.linspace(.25,.68,87):
        parts = [m for _,m in cradle(a)]
        assert seated(parts)
        assert all(m.is_volume for m in parts)
        assert parts[0].volume==pytest.approx(.14*(.78*.32-hole))
        assert parts[2].volume==pytest.approx(.196*(4.85*.32-hole))
        assert parts[3].bounds[0,2]>.16
        # Rail top is .62 below pivot; check full width of the rail.
        assert .22*np.tan(a)+.16/np.cos(a)<.62
    with pytest.raises(ValueError):
        list(cradle(.7))


def test_procession():
    c = Counter(r for r,_ in builder('ayutthaya')())
    assert c['sweep']==c['blade']==c['pin']==180 and c['lug']==360
    assert c['ridge']==14 and c['mast']==5 and c['vermilion']==60
    assert c['rib']==2460 and c['board']==1200 and c['keel']==300
