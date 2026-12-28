from collections import Counter
from math import sin
import numpy as np
import pytest
from core.architecture.tottori import ratchet, STEP
from core.architecture.timber_monuments import builder


def seated(parts):
    bearings = parts[0:4:2]
    shaft,drum,wheel = parts[4:7]
    dog,guide,back = parts[-3:]
    if not np.allclose(shaft.bounds[:,2],[-1.32,.98]) or not np.allclose(drum.bounds[:,2],[-.52,.52]):
        return False
    for s,b,bush in zip((-1,1),bearings,parts[1:4:2]):
        if not np.allclose(b.centroid,[0,0,s*.68]) or not np.allclose(b.centroid,bush.centroid):
            return False
    for hub in [parts[1],parts[3],wheel,drum]:
        for z in hub.bounds[:,2]:
            for x,y,_ in shaft.vertices:
                if not np.any(np.all(np.isclose(hub.vertices,[x,y,z]),axis=1)):
                    return False
    for x,_,z in dog.vertices:
        if not np.any(np.all(np.isclose(guide.vertices,[x,1.22,z]),axis=1)):
            return False
    if not np.allclose(back.bounds,[[-.5,.5,-.84],[.5,1.22,-.52]]):
        return False
    if not np.isclose(dog.bounds[0,1],.91):
        return False
    for tooth in parts[7:-3]:
        if sum(np.any(np.all(np.isclose(wheel.vertices,v),axis=1)) for v in tooth.vertices)!=4:
            return False
    return True


@pytest.mark.parametrize('i',range(26))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(i,delta):
    parts = [m for _,m in ratchet()]
    assert seated(parts)
    parts[i].apply_translation(delta)
    assert not seated(parts)


def test_detents():
    for i in range(16):
        parts = [m for _,m in ratchet(i*STEP)]
        tip = parts[7+(-i)%16]
        assert np.any(np.all(np.isclose(tip.vertices,[0,1.1,-.84]),axis=1))
        assert parts[6].volume==pytest.approx(.34*(8*.8**2*sin(STEP)-.24**2))
        assert sum(t.volume for t in parts[7:-3])==pytest.approx(.34*8*.8*.3*sin(STEP))
    with pytest.raises(ValueError):
        list(ratchet(STEP/2))
    for a in np.linspace(0,STEP,17):
        parts = [m for _,m in ratchet(a,.24)]
        assert max(t.bounds[1,1] for t in parts[7:-3])<parts[-3].bounds[0,1]


def test_palace():
    c = Counter(r for r,_ in builder('tottori')())
    assert c['bow']==2720 and c['nashi']==2560 and c['tooth']==160
    assert c['kawara']==15360 and c['kusabi']==156 and c['strut']==192
