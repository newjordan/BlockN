from collections import Counter
import numpy as np
import pytest
from core.architecture.wakayama import carriage, flight, DECK
from core.architecture.timber_monuments import builder


def fitted(p):
    shoe = p[6]
    if not np.allclose(shoe.bounds,[[8,6.84,-.105],[14,7.2,.105]]):
        return False
    for j,x in enumerate((9,13)):
        stem = p[3*j]
        if not np.allclose(stem.bounds,[[x-.23,-.6,-.16],[x+.23,6.84,.16]]):
            return False
        for k,s in enumerate((-1,1)):
            jaw = p[3*j+k+1]
            if not np.allclose(jaw.bounds[:,0],stem.bounds[:,0]):
                return False
            for y in shoe.bounds[:,1]:
                lip = jaw.vertices[np.isclose(jaw.vertices[:,1],y),2]*s
                edge = shoe.vertices[np.isclose(shoe.vertices[:,1],y),2].max()
                if len(lip)!=4 or not np.allclose(sorted(lip),[edge,edge,.16,.16]):
                    return False
    return np.allclose(p[7].bounds[:,1],[7.2,7.38]) and np.allclose(p[7].bounds.mean(0)[[0,2]], [11*np.cos(np.pi/162),0])


@pytest.mark.parametrize('i',range(8))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(i,delta):
    p = [m for _,m in carriage(7.38)]
    assert fitted(p)
    p[i].apply_translation(delta)
    assert not fitted(p)


def test_capture():
    p = [m for _,m in carriage(7.38)]
    assert p[1].volume+p[2].volume+p[6].volume*.46/6 == pytest.approx(.46*.36*.32)
    p[6].vertices[:,1] = 14.04-p[6].vertices[:,1]
    assert not fitted(p)


def test_stairs():
    for side in (-1,1):
        steps = [m for r,m in flight(side) if r=='fanstep']
        for a,b in zip(steps,steps[1:]):
            assert a.vertices[[2,6]]==pytest.approx(b.vertices[[1,5]])
        assert steps[-1].bounds[1,1]==pytest.approx(DECK)
        assert steps[-1].vertices[0,2]==pytest.approx(-17)
    counts = Counter(r for r,m in builder('wakayama')())
    assert counts['fanstep']==162 and counts['fork']==648 and counts['pier']==225
    assert counts['spire']==2 and counts['kawara']>10000
