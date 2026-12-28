from collections import Counter
import numpy as np
import pytest
from core.architecture.kalota import chime, trunnion, rotation_matrix
from core.architecture.timber_monuments import builder


def seated(parts):
    for m,(a,b,r) in zip(parts,[(-.48,-.22,.16),(.22,.48,.16),(-.21,.21,.163),(-.67,.67,.16)]):
        if not np.allclose(m.bounds[:,0],[a,b]):
            return False
        for end in (a,b):
            ring = m.vertices[np.isclose(m.vertices[:,0],end),1:]
            radii = np.linalg.norm(ring,axis=1)
            if np.isclose(radii,r).sum()!=32:
                return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,shift):
    parts = [m for _,m in trunnion()]
    assert seated(parts)
    parts[index].apply_translation(.02*shift)
    assert not seated(parts)


def test_swing():
    west,east,eye,peg,*bell = [m for _,m in chime()]
    # Inscribed radius of polygon bore exceeds circumradius of peg at every phase.
    assert .163*np.cos(np.pi/32)>.16
    for angle in np.linspace(-.2,.2,41):
        turn = rotation_matrix(angle,[1,0,0])
        moving = [m.copy().apply_transform(turn) for m in [eye,*bell]]
        assert seated([west,east,moving[0],peg])
        assert moving[0].bounds[1,1]<.6
        for m in moving:
            lo,hi = m.bounds
            assert lo[1]>-4 and lo[2]>-1.7 and hi[2]<1.7
            assert hi[1]<-.6 or (lo[0]>-.22 and hi[0]<.22)


def test_green():
    c = Counter(r for r,m in builder('kalota')())
    assert c['eye']==c['west']==c['east']==c['peg']==9
    assert c['mast']==5 and c['brace']==40 and c['spindle']==576
    assert sum(c[r] for r in ('slate','ash','smoke'))==23424
