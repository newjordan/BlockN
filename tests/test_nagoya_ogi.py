from collections import Counter
import numpy as np
import pytest
from core.architecture.nagoya_ogi import fan, RADII
from core.architecture.timber_monuments import builder


def seated(parts):
    arbor,button,*leaves = parts
    if not np.allclose(arbor.bounds,[[-.25,-.25,-.2],[.25,.25,1.36]]):
        return False
    if not np.allclose(button.bounds,[[-.24,-.24,1.2],[.24,.24,1.36]]):
        return False
    for i,m in enumerate(leaves):
        bore = np.linalg.norm(m.vertices[:,:2],axis=1)
        if not np.allclose(m.bounds[:,2],np.array([.004,.076])+i*.08):
            return False
        if np.isclose(bore,RADII[i//3]+.004).sum()!=64:
            return False
    return True


@pytest.mark.parametrize('index',range(17))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.012)
def test_damage(index,delta):
    parts = [m for _,m in fan()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_sweep():
    for t in np.linspace(0,1,41):
        parts = [m for _,m in fan(t)]
        assert seated(parts)
        for j,r in enumerate(RADII):
            journal = parts[0].vertices
            ring = journal[np.isclose(journal[:,2],.24*j),:2]
            assert np.isclose(np.linalg.norm(ring,axis=1),r).sum()==32
            assert (r+.004)*np.cos(np.pi/32)>r
        for i,m in enumerate(parts[2:]):
            tip = m.vertices[np.linalg.norm(m.vertices[:,:2],axis=1)>5].mean(0)
            assert np.isclose(np.arctan2(-tip[0],tip[1]),(i-7)*.18*t)


def test_guild():
    counts = Counter(role for role,_ in builder('nagoya_ogi')())
    assert counts['arbor']==counts['button']==27 and counts['hinoki']==135
    assert counts['post']==162 and counts['kawara']==33048 and counts['masu']==324
