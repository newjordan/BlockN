from collections import Counter
from math import sin, cos, pi
import numpy as np
import pytest
from core.architecture.kiku import truss, collar
from core.architecture.timber_monuments import builder


def registered(parts):
    head,shoe,rib,link,p,q,r = parts
    for front,back,pin in [(head,rib,p),(link,shoe,q),(link,rib,r)]:
        c = pin.bounds.mean(0)
        if not np.isclose(c[2],.165):
            return False
        for stock,z in [(front,.33),(back,0)]:
            d = np.linalg.norm(stock.vertices[:,:2]-c[:2],axis=1)
            if np.isclose(d,.164).sum()!=64 or not np.isclose(stock.centroid[2],z):
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(7))
def test_damage(index,axis):
    parts = [m for _,m in truss(.62)]
    assert registered(parts)
    parts[index].apply_translation(.02*axis)
    assert not registered(parts)


def test_stroke():
    for a in np.linspace(.24,.98,38):
        parts = [m for _,m in truss(a)]
        assert registered(parts) and all(m.is_volume for m in parts)
        head,shoe,rib,link,p,q,r = parts
        assert np.allclose(q.centroid-p.centroid,[0,-10*sin(a),0])
        assert np.allclose(r.centroid-p.centroid,[5*cos(a),-5*sin(a),0])
        for m,length in [(rib,11.29),(link,5.58)]:
            assert m.euler_number==-2
            assert m.volume==pytest.approx(.3*(length*.58-32*.164**2*sin(pi/16)))
            assert m.bounds[0,0]>2.4
        assert .16<.164*cos(pi/32)
        ring = collar(q.centroid[1],1.18)
        assert ring.bounds[0,0]-1.15==pytest.approx(.03)
        assert np.isclose(shoe.bounds[0,0],ring.bounds[1,0])


def test_festival():
    c = Counter(k for k,_ in builder('kiku')())
    assert c['rib']==c['slider']==c['strut']==36 and c['pin']==108
    assert c['batten']==1512 and c['bench']==96
    assert sum(c[k] for k in ('gold','rose','amber','scarlet','ivory'))==18144+12
