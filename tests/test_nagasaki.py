from collections import Counter
import numpy as np
import pytest
from core.architecture.nagasaki import pivot, poses
from core.architecture.timber_monuments import builder


def registered(parts):
    for m,(a,b),radius in zip(parts,[(-.34,-.15),(.15,.34),(-.14,.14),(-.41,.41),(.41,.49)],
                              [.104,.104,.104,.1,.17]):
        if not np.allclose(m.bounds[:,1],[a,b]):
            return False
        for h in (a,b):
            ring = m.vertices[np.isclose(m.vertices[:,1],h)][:,[0,2]]
            if np.count_nonzero(np.isclose(np.linalg.norm(ring,axis=1),radius))!=32:
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(5))
def test_shift(axis,index):
    parts = [m for _,m in pivot(-.36)]
    assert registered(parts)
    parts[index].apply_translation(.04*axis)
    assert not registered(parts)


def test_sweep():
    for angle in np.linspace(-.4,.4,41):
        parts = [m for _,m in pivot(angle)]
        assert registered(parts)
        assert [m.euler_number for m in parts]==[0,0,0,2,2]
        # Neither shank can reach the opposing full-depth spine shoulder.
        assert parts[2].bounds[0,2]>-.7
        assert parts[0].bounds[1,2]<.7
    for s in (-1,1):
        frames = list(poses(s))
        for a,b in zip(frames,frames[1:]):
            np.testing.assert_allclose(a@[0,0,2,1],b[:,3],atol=1e-10)
            assert (a[:3,2]@b[:3,2])>np.cos(.4)


def test_ways():
    counts = Counter()
    ends = []
    for role,m in builder('nagasaki')():
        counts[role]+=1
        if role=='board' and m.extents[0]==10:
            ends.append(m.bounds[1])
    for ramp in np.split(np.array(ends),2):
        np.testing.assert_allclose(ramp[:,2],np.arange(-53.75,6.1,.25))
        np.testing.assert_allclose(ramp[:,1],11+ramp[:,2]/6)
    assert counts['spine']==56 and counts['fork']==108
    assert counts['peg']==counts['tongue']==54 and counts['rib']==1120
    assert counts['kawara']==12*sum(2*round(n*4.5) for n in (26,14,18,10,10,6))
