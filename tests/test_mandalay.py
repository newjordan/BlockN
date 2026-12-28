from collections import Counter
import numpy as np
import pytest
from core.architecture.mandalay import cradle
from core.architecture.timber_monuments import builder


def seated(stock):
    shaft,*layers,pin = stock
    for i in range(0,12,4):
        bottom,top,front,back = layers[i:i+4]
        for a,b in [(bottom,shaft),(top,pin),(front,bottom),(back,bottom)]:
            if not np.isclose(a.bounds[0,1],b.bounds[1,1]):
                return False
        for m in (bottom,top,front,back):
            if not np.allclose(m.bounds[:,0],bottom.bounds[:,0]):
                return False
            if not np.isclose(m.bounds[:,2].mean(),0) and m in (bottom,top):
                return False
        if not (np.allclose([front.bounds[1,2],back.bounds[0,2]],pin.bounds[:,2]) and
                np.allclose(front.bounds[:,1],pin.bounds[:,1]) and
                np.allclose(back.bounds[:,1],pin.bounds[:,1])):
            return False
    return (np.allclose(shaft.bounds.mean(0)[::2],pin.bounds.mean(0)[::2]) and
            np.allclose([layers[i].bounds[0,0] for i in (0,4,8)],[-.36,-.14,.14]))


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('piece',range(14))
def test_bore_damage(piece,axis):
    stock = [m for _,m in cradle(3,11.36)]
    assert seated(stock)
    stock[piece].apply_translation(axis*.08)
    assert not seated(stock)


def test_palace():
    counts = Counter(role for role,m in builder('mandalay')())
    assert counts['pin']==196 and counts['hammer']==784
    assert counts['transfer']==49 and counts['hti']==13
    assert counts['shingle']==16800 and counts['flame']==1680
    assert counts['mat']==192 and counts['throne']==1


def aligned(parts):
    from itertools import product
    comb,*blades,peg = parts
    def contains(mesh,point):
        return np.isclose(mesh.vertices,point).all(1).any()
    for x,y,z in product((-.75,.75),(.52,.68),(-.08,.08)):
        if not contains(peg,[x,y,z]):
            return False
    for s,arm in zip((-1,0,1),blades):
        for dx,y,z in product((-.08,.08),(.52,.68),(-.08,.08)):
            if not all(contains(m,[s*.32+dx,y,z]) for m in (comb,arm)):
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('piece',range(5))
def test_fan_damage(piece,axis):
    from core.architecture.mandalay import fan
    stock = [m for _,m in fan()]
    assert aligned(stock) and all(m.is_volume for m in stock)
    stock[piece].apply_translation(axis*.04)
    assert not aligned(stock)


def test_gateway_bearings():
    from core.architecture.mandalay import gateway
    counts = Counter()
    beams = []
    seats = []
    for role,m in gateway():
        counts[role] += 1
        if role=='bent':
            beams.append(m.bounds)
        if role=='teak' and m.bounds[0,1]>3:
            seats.append(m.bounds.mean(0)*[1,0,1]+[0,m.bounds[0,1],0])
    for p in seats:
        assert any(np.isclose(b[1,1],p[1]) and (b[0]<=p).all() and (p<=b[1]).all() for b in beams)
    assert len(seats)==32 and counts['comb']==counts['drift']==54
    assert counts['blade']==162 and counts['jade']+counts['emerald']==6048
