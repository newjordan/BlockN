from collections import Counter
import numpy as np
import pytest
from core.architecture.kelantan import hanger
from core.architecture.timber_monuments import builder


def fit(parts):
    tie,king,heel,wedge = parts
    for m in (tie,king):
        x,y,z = m.vertices.T
        if not all(np.any(np.all(np.isclose(m.vertices,[a,b,c]),1))
                   for a in (-.24,.24) for b in (15,15.8) for c in (-.22,.22)):
            return False
    x,y,z = king.vertices.T
    if not np.allclose(np.unique(y[abs(x)==.13])[:3],[14.27,14.6,15]):
        return False
    for m,h in [(heel,14.6),(wedge,15)]:
        x,y,z = m.vertices.T
        if not (np.allclose(abs(x),.13) and np.allclose(abs(z),.83) and
                np.all(np.isclose(y,h)|np.isclose(y+.14*z,14.8))):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(4))
def test_damage(axis,index):
    parts = [m for _,m in hanger()]
    assert fit(parts)
    parts[index].apply_translation(.025*axis)
    assert not fit(parts)


def test_counterkeys():
    tie,king,heel,wedge = [m for _,m in hanger()]
    assert tie.volume == pytest.approx(.8*(16.8*.8-.48*.44))
    assert king.volume == pytest.approx(9.7*.84**2+.44*(1.53*.48-.4*.26))
    assert heel.volume+wedge.volume == pytest.approx(.4*.26*1.66)
    for d in np.linspace(0,1.3,66):
        for sign,m in [(-1,heel),(1,wedge)]:
            x,y,z = (m.vertices+[0,0,sign*d]).T
            assert min(sign*(y+.14*z-14.8))>=.14*d-1e-9
            assert min(y)>=14.6 and max(y)<=15
    assert d-.83>.4


def test_palace():
    c = Counter(r for r,m in builder('kelantan')())
    assert c['king']==c['heel']==c['wedge']==c['tie']==13
    assert c['post']==78 and c['kawara']==18792 and c['barge']==12 and c['tread']==26
