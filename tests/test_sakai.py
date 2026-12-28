from collections import Counter
from math import sin,cos,dist
import numpy as np
import pytest
from core.architecture.sakai import comb,intervals,track
from core.architecture.timber_monuments import builder


def seated(parts):
    beam = parts[0]
    for i,r in [(1,1.4),(3,10.6)]:
        rod,key = parts[i:i+2]
        for x in (-.09,.09):
            for s in (-1,1):
                for y in (4.5,5):
                    if not np.any(np.all(np.isclose(beam.vertices,[x,y,r+s*.12]),axis=1)):
                        return False
                for y in (4.5,4.32+.16*x):
                    if not np.any(np.all(np.isclose(rod.vertices,[x,y,r+s*.08]),axis=1)):
                        return False
                if not np.allclose(key.bounds[:,2],[r-.08,r+.08]): return False
                if not np.isclose(key.bounds[1,1],4.5): return False
                if not np.isclose(key.bounds[0,1],4.32-.4*.16): return False
                if not np.allclose(key.bounds[:,0],[-.4,.4]): return False
    return True


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_damage(i,axis):
    parts = [m for _,m in comb()]
    assert seated(parts)
    parts[i].apply_translation(.025*axis)
    assert not seated(parts)


def test_stock():
    beam,rod,key,*_ = [m for _,m in comb()]
    assert np.isclose(beam.volume,.36*.5*10-2*.18*.24*.5)
    assert np.isclose(rod.volume,.18*.24*5.88-.18*.16*.18)
    assert np.isclose(key.volume,.8*.16*.18)


def test_hours():
    lengths = np.zeros(12)
    last = (0,2)
    def xy(a,r): return r*sin(a),r*cos(a)
    for n,p,q in intervals():
        assert last==p
        lengths[n] += dist(xy(*p),xy(*q))
        last = q
    assert np.ptp(lengths)<1e-10 and 25<lengths[0]<26
    assert all(m.is_volume for _,m in track())


def test_hall():
    c = Counter(role for role,_ in builder('sakai')())
    assert c['comb']==12 and c['kusabi']==c['hanger']==24
    assert c['kawara']==23680 and c['tooth']==97 and c['bronze']==779
