from collections import Counter
import numpy as np
import pytest
from core.architecture.bizen import scissors, loft
from core.architecture.timber_monuments import builder


def fits(parts):
    front,rear,head,bolt,tusk = parts
    def same(a,b):
        return np.allclose(a,b,atol=1e-9,rtol=0)
    for blade in (front,rear):
        bore = blade.vertices[abs(blade.vertices[:,0])<.2,:2]
        if not same([bore.min(0),bore.max(0)],bolt.bounds[:,:2]):
            return False
    slot = bolt.vertices[abs(bolt.vertices[:,0])<.09][:,[0,2]]
    return (same([slot.min(0),slot.max(0)],tusk.bounds[:,[0,2]]) and
            same(head.bounds.mean(0)[:2],bolt.bounds.mean(0)[:2]) and
            same(tusk.bounds.mean(0)[1],bolt.bounds.mean(0)[1]) and
            same([front.bounds[0,2],front.bounds[1,2],rear.bounds[1,2],head.bounds[1,2]],
                 [head.bounds[1,2],rear.bounds[0,2],tusk.bounds[0,2],bolt.bounds[0,2]]))


@pytest.mark.parametrize('i',range(5))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in scissors()]
    assert fits(parts)
    parts[i].apply_translation(.018*d)
    assert not fits(parts)


def test_withdrawal():
    a,b,_,bolt,key = [m for _,m in scissors()]
    assert a.volume==pytest.approx((7.5*.5-.24**2)*.28)
    assert b.volume==pytest.approx(a.volume)
    assert bolt.volume==pytest.approx(.93*.24**2-.12*.18*.24)
    # Intersection of lifted key with bolt envelope stays within the empty slot.
    for lift in np.linspace(0,.5,51):
        lower = np.maximum(key.bounds[0]+[0,lift,0],bolt.bounds[0])
        upper = np.minimum(key.bounds[1]+[0,lift,0],bolt.bounds[1])
        assert np.prod(np.maximum(0,upper-lower))==pytest.approx(.12*.18*np.clip(.49-lift,0,.24))
    assert lower[1]>upper[1]


def test_scribed_seats():
    frame = [m for r,m in loft() if r=='strut']
    assert len(frame)==10
    for m in frame:
        for x,y,z in m.vertices:
            assert y==pytest.approx(6.25-.4*abs(x) if y<5 else 8.5-.5*abs(x))


def test_hillside():
    c = Counter(r for r,m in builder('bizen')())
    assert c['earth']==11 and c['terrace']==6 and c['tread']==120
    assert c['blade']==60 and c['bolt']==c['tusk']==30
    assert c['ware']==1800 and c['kawara']==20736 and sum(c.values())==29325
