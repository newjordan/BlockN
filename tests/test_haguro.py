from collections import Counter
import numpy as np
import pytest
from core.architecture.haguro import fan
from core.architecture.timber_monuments import builder


def fitted(parts):
    heel,seat,tusk,key,left,right = parts
    def same(a,b):
        return np.allclose(a,b,atol=1e-8,rtol=0)
    def matches(a,b):
        return (np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)<1e-8).sum()
    return (matches(seat,tusk)==4 and matches(seat,left)==matches(seat,right)==2
            and same(heel.bounds.mean(0)[[0,2]],tusk.bounds.mean(0)[[0,2]])
            and same(heel.bounds[0,1],tusk.bounds[1,1])
            and same(key.bounds.mean(0),tusk.vertices[4:8].mean(0)-[.06,0,0]))


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('direction',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,direction):
    parts = [m for _,m in fan(-18/19,4)]
    assert fitted(parts)
    parts[index].apply_translation(.025*direction)
    assert not fitted(parts)


def test_shears():
    for i in range(-9,10):
        parts = [m for _,m in fan(2*i/19,6)]
        assert fitted(parts)
        _,seat,tusk,key,*_ = parts
        assert seat.volume==pytest.approx((.32*.5-.12*.2)*.3)
        assert tusk.volume==pytest.approx((.56*.2-.12*.1)*.12)
        key.vertices[:,0] -= key.vertices[:,2]*2*i/19
        assert np.allclose(key.bounds[:,1:],[[4.8,6.19],[4.9,6.31]])


def test_ascent():
    c = Counter(role for role,m in builder('haguro')())
    assert c['seat']==c['lock']==380 and c['kawara']==12160
    assert c['taruki']==5320 and c['approach']==96 and c['light']==32
