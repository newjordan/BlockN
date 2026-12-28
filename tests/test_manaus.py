from collections import Counter
import numpy as np
import pytest
from core.architecture.manaus import galleries, crown, shell, PITCH
from core.architecture.timber_monuments import builder


def matches(a,b):
    return all(np.isclose(b,p,atol=1e-9,rtol=0).all(1).any() for p in a)


def seated(parts):
    return all(matches(a.vertices[1::2],b.vertices[::2])
               for a,b in zip(parts,parts[1:]))


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.035)
def test_damage(index,delta):
    parts = [m for i in (95,0) for _,m in crown(i)]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_ring():
    parts = [m for i in range(96) for _,m in crown(i)]
    assert seated(parts+parts[:1])
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(48*7*np.sin(PITCH))
    for i in range(96):
        ribs = [m for r,m in shell(i) if r=='rib']
        assert matches(ribs[0].vertices[[0,1]],np.vstack([m.vertices for m in parts[3*i:3*i+3]]))
        assert all(matches(a.vertices[4:],b.vertices[:4]) for a,b in zip(ribs,ribs[1:]))
        shoes = [m for r,m in galleries(i) if r=='springer']
        assert len(shoes)==9
        for rib,shoe in zip(ribs[-9:],shoes):
            assert matches(rib.vertices[[0,1,4,5]],shoe.vertices[[2,3,6,7]])
        assert np.allclose(ribs[-1].vertices[4:6,1],20)


def test_house():
    c = Counter(r for r,m in builder('manaus')())
    assert c['drift']==96 and c['column']==384 and c['loge']==216
    assert c['rib']==sum(c[r] for r in ('lemon','azure','jade','ivory'))==6912
