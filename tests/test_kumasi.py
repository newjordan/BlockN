from collections import Counter
import numpy as np
import pytest
from core.architecture.kumasi import transom
from core.architecture.timber_monuments import builder


def fits(parts):
    rail,stile,boss,neck,tip,pin = parts
    def same(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    def hole(m):
        v = m.vertices[[4,5,6,7,12,13,14,15]]
        return np.array([v.min(0),v.max(0)])
    return (same(hole(rail),neck.bounds) and same(hole(stile),tip.bounds-[[0,0,0],[0,0,.1]])
            and same(boss.centroid,neck.centroid-[0,0,.1])
            and same(hole(tip),pin.bounds+[[.12,0,0],[-.12,0,0]]))


@pytest.mark.parametrize('i',range(6))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in transom()]
    assert fits(parts)
    parts[i].apply_translation(.015*d)
    assert not fits(parts)


def test_lock():
    rail,stile,_,neck,tip,pin = [m for _,m in transom()]
    assert rail.volume+neck.volume==pytest.approx(2.64*.24*.14)
    assert stile.volume==pytest.approx((1.6*.24-.01)*.14)
    assert tip.volume==pytest.approx(.01*.24-.04**2*.1)
    assert pin.bounds[0,2]==stile.bounds[1,2]
    assert pin.extents[0]>stile.extents[0]


def test_court():
    c = Counter(role for role,m in builder('kumasi')())
    assert c['pin']==c['stile']==96 and c['diamond']==1536
    assert c['reed']+c['straw']==19456 and c['king']==52 and c['post']==104
