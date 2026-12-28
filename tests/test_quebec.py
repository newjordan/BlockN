from collections import Counter
import numpy as np
import pytest
from core.architecture.quebec import hinge, chain
from core.architecture.timber_monuments import builder


def seated(parts):
    *leaves,pin,head = parts
    axis = pin.bounds.mean(0)[[0,2]]
    if not np.allclose(axis,head.bounds.mean(0)[[0,2]]):
        return False
    if not np.isclose(pin.bounds[1,1],head.bounds[0,1]):
        return False
    for j,m in enumerate(leaves):
        if not np.allclose(m.bounds[:,1],head.bounds[0,1]-.16*np.array([5-j,4-j])):
            return False
        r = np.linalg.norm(m.vertices[:,[0,2]]-axis,axis=1)
        if np.count_nonzero(np.isclose(r,.133))!=96:
            return False
    return True


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in hinge(.23)]
    assert seated(parts)
    parts[i].apply_translation(.02*d)
    assert not seated(parts)


def test_swing():
    for a in np.linspace(-.4,.4,81):
        parts = [m for _,m in hinge(a)]
        assert seated(parts)
        for m in parts[:5]:
            assert m.is_volume
            assert m.volume==pytest.approx(.16*(.76*2.28-24*.133**2*np.sin(np.pi/24)))
        assert np.linalg.norm(parts[5].vertices[:,[0,2]],axis=1).max()<.133*np.cos(np.pi/48)
        angles = np.array([0,a,0,-a,0])
        centers = chain(angles)
        ends = 8*np.column_stack([np.cos(angles),-np.sin(angles)])
        assert np.allclose((centers+ends)[:-1],(centers-ends)[1:])
        # Separating axis normal to the upstream raft's end face.
        assert 1.9+1.9*np.cos(a)-4.8*abs(np.sin(a))>0
    with pytest.raises(ValueError):
        list(hinge(.41))


def test_train():
    counts = Counter(r for r,_ in builder('quebec')())
    assert counts['pin']==18 and counts['fork']==54 and counts['tongue']==36
    assert counts['cargo']==1548 and counts['binder']==147
    assert counts['crib']==792 and counts['bunk']==180
    assert counts['shake']+counts['heart']==15960
