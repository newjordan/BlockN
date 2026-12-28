from collections import Counter
import numpy as np
import pytest
from core.architecture.yamato import shutter, STEP, tier
from core.architecture.timber_monuments import builder


def aligned(parts,stop):
    axle,eye,stile,stay,peg,journal = parts
    origin = axle.bounds.mean(0)
    for m,x in zip(parts[1:],[-1.38,-1.38,-1.55,-1.46,-1.7]):
        if not np.isclose(m.bounds.mean(0)[0]-origin[0],x):
            return False
    for m,r in [(eye,.082),(journal,.08)]:
        if np.isclose(np.linalg.norm((m.vertices-origin)[:,1:],axis=1),r).sum()!=64:
            return False
    for m,w in [(peg,.058),(stile,.06),(stay,.06)]:
        c,s = np.cos(stop*STEP),np.sin(stop*STEP)
        v = (m.vertices-origin)[:,1:] @ [[c,-s],[s,c]] + [1.44,0]
        if np.all(np.isclose(abs(v),w),axis=1).sum()!=8:
            return False
    return True


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(i,delta):
    parts = [m for _,m in shutter(4)][:6]
    assert aligned(parts,4)
    parts[i].apply_translation(delta)
    assert not aligned(parts,4)


def test_index():
    for stop in range(7):
        parts = [m for _,m in shutter(stop)]
        assert all(m.is_volume for m in parts)
        assert aligned(parts[:6],stop)
        stay = parts[3]
        assert stay.euler_number==-12
        assert stay.volume==pytest.approx(7*.12*((1.64**2-1.24**2)*np.sin(STEP)/2-.12**2))
        assert parts[3].bounds[1,0]<parts[2].bounds[0,0]
    with pytest.raises(ValueError):
        list(shutter(7))


def test_tier_bearings():
    stock = list(tier(5,9,0,False,True))
    for r,m in stock:
        if r=='joist':
            tie, = [b for k,b in stock if k=='nuki' and np.isclose(b.centroid[0],m.centroid[0])]
            assert tie.bounds[1,1]==pytest.approx(m.bounds[0,1])
            assert m.bounds[1,1]==pytest.approx(8.84-.18)


def test_court():
    c = Counter(r for r,m in builder('yamato')())
    assert c['axle']==116 and c['stay']==c['peg']==232
    assert c['ridge']==7 and c['lath']==1740 and c['kawara']>20000
