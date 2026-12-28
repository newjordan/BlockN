import numpy as np
import pytest
from core.architecture.umijo import drawbridge, block
from core.architecture.timber_monuments import builder


def test_bored_seats():
    parts = list(drawbridge(61))
    def fitted():
        for role,count,r in [('boss',4,.24),('housing',2,.31),('liner',2,.242)]:
            group = [m for k,m in parts if k==role]
            if len(group)!=count:
                return False
            for m in group:
                radii = np.linalg.norm(m.vertices[:,:2],axis=1)
                if not np.allclose(np.sort(radii)[:96],r):
                    return False
        return True
    assert fitted()
    i = next(i for i,(r,m) in enumerate(parts) if r=='liner')
    parts[i][1].apply_translation([.01,0,0])
    assert not fitted()
    parts.pop(i)
    assert not fitted()


def test_landing_and_travel():
    parts = list(drawbridge(0))
    def seated():
        lo,hi = next(m.bounds for r,m in parts if r=='landing')
        ribs = [m.bounds for r,m in parts if r=='rib']
        return len(ribs)==4 and all(np.isclose(a[1],hi[1]) and b[0]>lo[0] and
                                    lo[2]<=a[2]<b[2]<=hi[2] for a,b in ribs)
    assert seated()
    next(m for r,m in parts if r=='rib').apply_translation([0,.04,0])
    assert not seated()
    for angle in range(0,86,5):
        for r,m in drawbridge(angle):
            if r in ('rib','boss','plank','heel','curb'):
                assert -.75 < m.bounds[0,0] and m.bounds[1,0]<12.1
    with pytest.raises(ValueError):
        list(drawbridge(90))


def test_boat_passage():
    parts = [(r,m.bounds) for r,m in builder('umijo')(angle=80)]
    assert len(parts)>10000
    assert sum(r=='outrigger' for r,_ in parts)==32
    def clear():
        return not any(np.all(lo<[3,6,20]) and np.all(hi>[-3,0,-22]) for _,(lo,hi) in parts)
    assert clear()
    for x in (-16,16):
        assert not any(np.all(lo<[x+.8,9.1,-5.7]) and np.all(hi>[x-.8,7.001,-6.3]) for _,(lo,hi) in parts)
    parts.append(('boom',block(-5,5,1,2,-1,1).bounds))
    assert not clear()
