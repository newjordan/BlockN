import numpy as np
import pytest
from core.architecture.aomori import scissors, hanger, hoist, members


def engaged(parts):
    keys = [m for r,m in parts if r=='drive']
    if len(keys)!=2:
        return False
    lower,upper = keys
    return (np.allclose(lower.vertices[[2,3,6,7]],upper.vertices[[0,1,4,5]])
            and np.allclose(lower.bounds[0],[-.92,15.4,-.11])
            and np.allclose(upper.bounds[1],[.92,15.68,.11])
            and sum(r=='jamb' and np.isclose(abs(m.bounds[:,2]).min(),.11)
                    for r,m in parts)==2)


def test_cotter():
    p = list(hanger())
    assert engaged(p) and not engaged(p[:-1]) and not engaged(p[1:3]+p[4:])
    p[-1][1].apply_translation([.1,0,0])
    assert not engaged(p)


def test_flush_scissors():
    p = [m for r,m in scissors() if r=='blade']
    a,b = p[1],p[4]
    assert np.isclose(a.bounds[1,2],b.bounds[0,2])
    for blade in (p[2],p[5]):
        tip = blade.vertices[abs(blade.vertices[:,0])>5]
        assert np.allclose(tip[:,1]+1.5*abs(tip[:,0]),26)
    b.apply_translation([0,0,-.1])
    assert a.bounds[1,2]>b.bounds[0,2]


def suspended(parts):
    shoes = [m.bounds for r,m in parts if r=='shoe']
    lines = [m.bounds for r,m in parts if r=='fall']
    return len(lines)==4 and all(np.isclose(b[1,1],12) and any(
        np.isclose(b[0,1],s[1,1]) and np.all(b[0,[0,2]]>=s[0,[0,2]])
        and np.all(b[1,[0,2]]<=s[1,[0,2]]) for s in shoes) for b in lines)


def clear(stock):
    return not any(np.all(b[1]>[16,.12,-30]) and np.all(b[0]<[20,5,30]) for b in stock)


def test_sled_and_wagon_paths():
    for t in (0,.5,1):
        p = list(hoist(t))
        assert suspended(p) and not suspended([(r,m) for r,m in p if r!='fall'])
        dict(p)['fall'].apply_translation([0,0,.2])
        assert not suspended(p)
    with pytest.raises(ValueError):
        list(hoist(-.1))
    stock = []
    for r,m in members():
        stock.append(m.bounds.copy())
        if r=='nuki':
            beam = stock[-1]
    assert clear(stock)
    beam[:,1] -= 1
    assert not clear(stock)
