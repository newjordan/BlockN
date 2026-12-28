from collections import Counter
from itertools import islice
import numpy as np
import pytest
from core.architecture.setouchi import gangway, hinge, reach
from core.architecture.timber_monuments import builder


def fitted(parts):
    for i,x,r in [(0,0,.155),(1,-.38,.155),(3,.38,.155),(5,0,.15)]:
        v = parts[i].vertices
        ring = v[np.isclose(np.linalg.norm(v[:,1:],axis=1),r)]
        if len(ring)!=96 or not np.allclose(ring.mean(0),[x,0,0]):
            return False
    return all(np.allclose(parts[i].bounds.mean(0),[x,0,0])
               for i,x in [(2,-.59),(4,.59)])


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(index,delta):
    parts = [m for _,m in hinge(1,.1)]
    assert fitted(parts)
    parts[index].apply_translation(delta)
    assert not fitted(parts)


def test_link_closure():
    for tide in np.linspace(-2,2,65):
        parts = [m for _,m in islice(gangway(tide),13)]
        beam = parts[-1].vertices.copy()
        for i,d,y,z in [(0,1,0,0),(6,-1,tide,-reach(tide))]:
            origin = [-1.5,y,z]
            joint = [m.apply_translation(-np.array(origin)) for m in parts[i:i+6]]
            assert fitted(joint)
            # Each stringer end shares all four corners with the rotating heel.
            v = joint[0].vertices
            corners = v[(d*v[:,2]<-1) & np.isclose(np.linalg.norm(v[:,1:],axis=1),np.sqrt(1.6))]+origin
            assert len(corners)==4 and all(np.isclose(beam,p).all(1).any() for p in corners)
            for fork in (joint[1],joint[3]):
                assert np.isclose(fork.vertices[:,2],d*1.2).sum()==26
    with pytest.raises(ValueError):
        reach(2.01)


def test_precinct():
    counts = Counter(role for role,m in builder('setouchi')())
    assert counts['pintle']==counts['tongue']==8 and counts['fork']==16
    assert counts['pontoon']==32 and counts['plank']==124
    assert counts['katsuogi']==30 and counts['king']>=30
    assert sum(counts[r] for r in ('needle','trunk','sun','gold'))==2880
