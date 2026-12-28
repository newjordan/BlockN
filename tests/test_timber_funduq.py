from collections import Counter
import numpy as np
import pytest
from core.architecture.timber_funduq import bracket
from core.architecture.timber_monuments import builder


def seated(parts):
    post,arm,key,*steps,plate = parts
    def same(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    x,y,z = post.vertices.T
    mortise = (abs(x)<.25)&(y>3.9)&(y<4.7)
    if not (same(abs(x[mortise]),.18) and same(abs(y[mortise]-4.3),.3)
            and same(abs(z[mortise]),.36)):
        return False
    x,y,z = arm.vertices.T
    if not (same(abs(y-4.3),.3) and same(z.min(),-2.5) and same(x[z>.9].min(),-.18)
            and same(x[z>.9].max(),.18)):
        return False
    for m in (arm,key):
        x,y,z = m.vertices.T
        slot = (abs(x)<.12)&(z>0)&(z<.8)
        rear = slot&(z>.4)
        if not (slot.sum()==8 and same(abs(x[slot]),.09) and same(z[slot&~rear],.36)
                and same(z[rear],.59+.16*(y[rear]-4.3))):
            return False
    for i,s in enumerate(steps):
        if not same(s.bounds[1],[.24,3.6+.2*i,-.36]):
            return False
    return same(plate.bounds[0],[-1.75,4.6,-2.38])


@pytest.mark.parametrize('index',range(7))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(index,axis):
    parts = [m for _,m in bracket()]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_cotter():
    post,arm,key,*_ = [m for _,m in bracket()]
    assert post.volume==pytest.approx(.72*(5*.72-.36*.6))
    assert arm.volume==pytest.approx(.6*(2.14*.6+1.32*.36-.18*.23))
    for d in np.linspace(0,.86,44):
        x,y,z = (key.vertices+[0,d,0]).T
        assert min(z)>=.36 and max(z-.16*(y-4.3))<=.59+1e-10
    assert min(y)>arm.bounds[1,1]


def test_court():
    c = Counter(role for role,m in builder('timber_funduq')())
    assert c['cotter']==c['corbel']==128 and c['scroll']==384
    assert c['gold']==1684 and c['arch']==2240 and c['rafter']==224
