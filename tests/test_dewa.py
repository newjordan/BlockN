from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.dewa import keyed, soffit
from core.architecture.timber_monuments import builder


def fits(parts):
    if not np.allclose(parts[2].bounds[:,2],[-.76,.76]):
        return False
    p = np.array(list(product([-.24,-.2,-.1,-.06,.06,.1,.2,.24],
                              [-.51,-.45,-.35,-.29,-.1],[-.3,-.26,-.12,-.08,.08,.12,.26,.3])))
    x,y,z = p.T
    y[y>-.4] += .06*z[y>-.4]
    pin = (abs(x)<.08)&(y>-.48)&(y<-.32+.06*z)
    leg = (abs(x)<.22)&(abs(z)>.1)&(abs(z)<.28)
    for m,expected in zip(parts,[~leg&~pin,leg&~pin,pin]):
        d = m.triangles[None]-p[:,None,None,:]
        a,b,c = (d/np.linalg.norm(d,axis=-1,keepdims=True)).transpose(2,0,1,3)
        inside = abs(np.arctan2((np.cross(a,b)*c).sum(-1),1+(a*b+b*c+c*a).sum(-1)).sum(1))>np.pi
        if not np.array_equal(inside,expected):
            return False
    return True


@pytest.fixture(scope='module')
def joint():
    parts = [m for _,m in keyed()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert fits(parts)
    return parts


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_shift(joint,index,axis):
    parts = joint.copy()
    parts[index] = parts[index].copy().apply_translation(.05*axis)
    assert not fits(parts)


def test_ascent():
    counts = Counter()
    end = height = 0
    for role,m in builder('dewa')():
        counts[role] += 1
        if role in ('step','landing'):
            assert m.bounds[0,2]==pytest.approx(end)
            height += .16*(role=='step')
            assert m.bounds[1,1]==pytest.approx(height)
            end = m.bounds[1,2]
        if role=='raker':
            x,y,z = m.vertices.T
            top = y>y.min()+2
            np.testing.assert_allclose(y[top],soffit(x[top],0)+2.4*np.floor(z[top]/9))
    assert (end,height)==pytest.approx((90,24))
    assert counts['raker']==counts['shoe']==counts['kusabi']==40
    assert counts['step']==150
