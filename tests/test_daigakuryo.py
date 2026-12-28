from collections import Counter
import numpy as np
import pytest
from core.architecture.daigakuryo import rainbow
from core.architecture.timber_monuments import builder


def registered(parts,r,h):
    beam = parts[0]
    for s,post,key in zip((-1,1),parts[1::2],parts[2::2]):
        for stock,xs,ys,z in [(post,(-.4,.4),(0,.78),.18),
                              (beam,(-.4,.4),(0,.78),.18),
                              (beam,(.4,.62),(.27,.51),.18),
                              (key,(.4,.62),(.27,.51),.57)]:
            for x in xs:
                for y in ys:
                    for d in (-z,z):
                        if not np.isclose(stock.vertices,[s*(r+x),h+y,d]).all(1).any():
                            return False
    return True


@pytest.mark.parametrize('r,h',[(12,9),(5,5)])
@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',np.eye(3))
def test_dislocated_rainbow(r,h,part,axis):
    parts = [m for _,m in rainbow(r,h)]
    assert all(m.is_volume for m in parts) and registered(parts,r,h)
    assert parts[0].volume==pytest.approx(.36*((2*r+1.84)*.78-2*.22*.24))
    assert parts[1].volume==pytest.approx(.64*(h+1.15)-.8*.36*.78)
    parts[part].apply_translation(axis*.1)
    assert not registered(parts,r,h)


def test_academy():
    c = Counter(role for role,_ in builder('daigakuryo')())
    assert c['key']==c['hashira']==c['pad']==2*c['koryo']==66
    assert c['tier']==24 and c['desk']==c['mat']==192
    assert c['scroll']==3360 and c['shelf']==280
    assert c['kawara']>14000
    assert c['masu']==396


def test_brackets_land_on_heads():
    from core.architecture.daigakuryo import hall
    for role,m in hall(12,9):
        if role=='masu' and np.isclose(m.bounds[0,1],10.5):
            x,_,z = m.bounds.mean(0)
            assert abs(x)==12 and z in range(-20,21,4)
