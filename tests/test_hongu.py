from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hongu import carriage, raft
from core.architecture.timber_monuments import builder


def seated(parts,h):
    def corners(m,x,r,y):
        return all(np.isclose(m.vertices,[x+i,y,k]).all(1).any()
                   for i,k in product((-r,r),repeat=2))
    for x,(guide,stop,heel,lip) in zip((-5,5),(parts[1:5],parts[5:])):
        if not corners(guide,x,.3,3) or not corners(stop,x,.49,3):
            return False
        for m,y,f in [(heel,h-1,h-1.12),(lip,h,h+.12)]:
            if not (corners(parts[0],x,.48,y) and corners(m,x,.48,y)
                    and corners(m,x,.61,f) and corners(m,x,.32,f)
                    and corners(m,x,.32,h-.5) and corners(m,x,.48,h-.5)):
                return False
    return True


@pytest.mark.parametrize('index',range(9))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,delta):
    parts = [m for _,m in carriage()]
    assert seated(parts,0)
    parts[index].apply_translation(delta)
    assert not seated(parts,0)


def test_travel_and_socket_volume():
    for h in np.linspace(-.7,.7,57):
        parts = [m for _,m in carriage(h)]
        assert seated(parts,h)
        assert parts[0].volume==pytest.approx(12*1.6-2*.96**2)
        for i in (3,4,7,8):
            assert parts[i].volume==pytest.approx(.5*(.96**2-.64**2)+.12*(1.22**2-.64**2))
    with pytest.raises(ValueError):
        list(carriage(.71))


def test_raft_bearings():
    stock = list(raft())
    assert all(m.is_volume for _,m in stock)
    for r,m in stock:
        if r in ('float','runner'):
            for role,b in stock:
                if role in ('collar','rib'):
                    assert np.isclose(m.bounds[int(r=='float'),1],b.bounds[int(r=='runner'),1])
                    assert b.bounds[0,0]<m.bounds[0,0]<m.bounds[1,0]<b.bounds[1,0]


def test_court():
    c = Counter(r for r,m in builder('hongu')())
    assert c['ridge']==12 and c['katsuogi']==72 and c['tread']==60
    assert c['guide']==c['lip']==c['heel']==20 and c['float']==130
