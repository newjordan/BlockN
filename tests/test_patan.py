from collections import Counter
import numpy as np
import pytest
from core.architecture.patan import sector, wheel, T
from core.architecture.timber_monuments import builder


def fits(parts):
    spoke,rim,key,left,right,shoe = parts
    origin = spoke.bounds.mean(0)-[0,1.49,0]
    for m,offset in zip((rim,key,left,right),([0,1.99,0],[0,2.2,0],
                         [-(2.30*T+.1)/2,2.23,0],[(2.30*T+.1)/2,2.23,0])):
        if not np.allclose(m.bounds.mean(0),origin+offset):
            return False
    seat = shoe.vertices[np.isclose(shoe.vertices[:,1],origin[1]+2.30)]
    return len(seat)==4 and np.allclose(seat.mean(0),origin+[1.15*T,2.30,0])


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in sector()]
    assert fits(parts)
    parts[index].apply_translation(.04*axis)
    assert not fits(parts)


def test_tusk_and_tread():
    s,r,k,l,h,t = [m for _,m in sector()]
    assert s.volume==pytest.approx(.32*.38*1.14+.2*.24*.48-.1*.08*.24)
    assert r.volume==pytest.approx(T*(2.16**2-1.82**2)*.56-.2*.24*.34)
    assert l.volume+h.volume==pytest.approx((T*(2.30**2-2.16**2)-.2*.14)*.56)
    assert t.volume==pytest.approx(T*(2.46**2-2.30**2)*.6)
    assert k.volume==pytest.approx(.1*.08*.72)
    for shift in np.linspace(0,.66,67):
        lo,hi = k.bounds+[0,0,shift]
        assert lo[0]>=-.05 and hi[0]<=.05 and lo[1]>=r.bounds[1,1] and hi[1]<=2.24
    assert lo[2]>s.bounds[1,2]


def test_stagger_and_inventory():
    shoes = [m for role,m in wheel() if role=='shoe']
    for a,b in zip(shoes,shoes[1:]+shoes[:1]):
        d = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
        assert (d<1e-7).sum()==4
    counts = Counter(role for role,_ in builder('patan')())
    assert counts['hub']==4 and counts['axle']==2
    assert counts['spoke']==counts['felloe']==counts['shoe']==counts['tusk']==48
    assert counts['reed']==counts['cane']==6400 and counts['binding']==21
