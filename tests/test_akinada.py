from collections import Counter
import numpy as np
import pytest
from core.architecture.akinada import cap
from core.architecture.timber_monuments import builder


def fitted(stock):
    foot,neck,a,b,lower,upper = stock
    def aligned(x,y):
        return np.allclose(x,y,atol=1e-8,rtol=0)
    def matches(m,n):
        return (np.linalg.norm(m.vertices[:,None]-n.vertices,axis=2)<1e-8).sum()
    return (aligned(foot.bounds[1,1],neck.bounds[0,1]) and
            aligned(foot.centroid[[0,2]],neck.bounds.mean(0)[[0,2]]) and
            matches(neck,a)==matches(neck,b)==2 and matches(a,b)==8 and
            matches(lower,upper)==4 and aligned(lower.bounds[0,1],a.bounds[1,1]) and
            aligned(upper.bounds[1,1],neck.vertices[4:8,1].max()) and
            aligned(lower.bounds.mean(0)[[0,2]],neck.bounds.mean(0)[[0,2]]))


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('direction',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,direction):
    stock = [m for _,m in cap()]
    assert fitted(stock)
    stock[part].apply_translation(direction*.03)
    assert not fitted(stock)


def test_packing():
    _,neck,a,b,l,u = [m for _,m in cap()]
    assert neck.volume==pytest.approx(.6*.6*.95-.24*.2*.6)
    assert a.volume+b.volume==pytest.approx((2*1.2-.6**2)*.5)
    assert l.volume+u.volume==pytest.approx(.2*.24*1.64)
    for dz in np.linspace(0,1.6,17):
        # Lower key enters from +Z. At both ends of overlap the gap closes linearly.
        for z in (dz-.82,.82):
            top = np.interp(z-dz,[-.82,.82],l.vertices.reshape(2,2,2,3)[0,1,:,1])
            bottom = np.interp(z,[-.82,.82],u.vertices.reshape(2,2,2,3)[0,0,:,1])
            assert bottom-top==pytest.approx(.08*dz)


def test_procession():
    c = Counter(role for role,m in builder('akinada')())
    assert c['neck']==90 and c['key']==c['cheek']==180
    assert c['kawara']==18144 and c['spar']==9072 and c['bracket']==216
