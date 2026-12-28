from collections import Counter
import numpy as np
import pytest
from core.architecture.adum import fan, socket, N, STEP
from core.architecture.timber_monuments import builder


def seated(parts):
    return all(np.allclose(a.vertices[4:],b.vertices[:4],rtol=0,atol=1e-9)
               for a,b in zip(parts[::2],parts[1::2]))


@pytest.mark.parametrize('i',range(2))
@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(i,index,delta):
    parts = [m for _,m in socket(i,23)]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


@pytest.mark.parametrize('h',[14,17,23])
def test_fan(h):
    for i in range(N):
        parts = list(fan(i,h))
        joint = [m for _,m in parts[:6]]
        assert seated(joint)
        assert sum(m.volume for m in joint)==pytest.approx(.6*(3.2**2-.32**2)*np.sin(STEP))
        radii = [np.linalg.norm(m.vertices[0,[0,2]]) for m in joint[1::2]]
        assert radii==pytest.approx([2.75,1.55,2.75] if not i%2 else [1.55,2.75,1.55])
        ribs = [m.vertices for r,m in parts if r=='rafter']
        assert all(np.allclose(a[4:],b[:4]) for a,b in zip(ribs,ribs[1:]))
        plate = dict(parts)['plate'].vertices
        for j in (0,4):
            assert np.allclose(ribs[13][j:j+2],np.array([[.6,.4],[.4,.6]])@plate[j+2:j+4])
        assert dict(parts)['post'].bounds[1,1]==plate[0,1]


def test_precinct():
    c = Counter(r for r,m in builder('adum')())
    assert c['post']==216 and c['finger']==648 and c['seat']==432
    assert c['straw']+c['ochre']+c['charcoal']==11664
