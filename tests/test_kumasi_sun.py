from collections import Counter
import numpy as np
import pytest
from core.architecture.kumasi_sun import sector, sun
from core.architecture.timber_monuments import builder


def fitted(parts,d):
    runner,crown,left,right,tongue = parts[:5]
    if not np.allclose([m.bounds.mean(0) for m in parts[:5]],
                       [[.595,27-d,0],[.59,27,0],[1.02,27-d,-.14],
                        [1.02,27-d,.14],[1.02,27,0]]):
        return False
    pins = []
    for i,eyes in zip((5,8,11),((2,14,3),(17,4,21),(18,15,22))):
        pin,a,b = parts[i:i+3]
        p = pin.bounds.mean(0)
        pins.append(p)
        if not np.allclose([a.bounds.mean(0),b.bounds.mean(0)],p+[[0,0,-.215],[0,0,.215]]):
            return False
        for j,z in zip(eyes,(-.14,0,.14)):
            bore = parts[j].vertices.reshape(16,4,3)[:,2:]
            if not np.allclose(bore.mean((0,1)),p+[0,0,z]):
                return False
            if not np.allclose(np.linalg.norm(bore[:,:,:2]-p[:2],axis=2),.083):
                return False
    return (np.allclose([np.linalg.norm(p-pins[2]) for p in pins[:2]],4) and
            np.allclose([m.bounds[0,0] for m in (left,right,tongue)],runner.bounds[1,0]))


@pytest.mark.parametrize('part',[*range(16),17,18,21,22])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(part,delta):
    parts = [m for _,m in sector(27,4)]
    assert fitted(parts,4)
    parts[part].apply_translation(delta)
    assert not fitted(parts,4)


def test_runner():
    for d in np.linspace(2,6,65):
        parts = [m for _,m in sector(27,d)]
        assert fitted(parts,d)
        for k in (16,19,23):
            for j in (k-2,k-1):
                distances = np.linalg.norm(parts[k].vertices[:,None]-parts[j].vertices,axis=2)
                assert (distances<1e-8).sum()==4
    for d in (1.99,6.01):
        with pytest.raises(ValueError):
            list(sector(27,d))


def test_shaft():
    shaft = next(m for r,m in sun(27,2,'ruby') if r=='shaft')
    for angle in np.arange(12)*np.pi/6:
        support = max(shaft.vertices @ [np.cos(angle),0,np.sin(angle)])
        assert support==pytest.approx(.4)
        assert .41-support==pytest.approx(.01)


def test_procession():
    counts = Counter(r for r,_ in builder('kumasi_sun')())
    assert counts['shaft']==13 and counts['pin']==468
    assert counts['strut']==counts['runner']==156
    assert counts['blade']==312 and counts['fringe']==780 and counts['seat']==104
