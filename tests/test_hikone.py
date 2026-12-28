import numpy as np
import pytest
from core.architecture import hikone as h
from core.architecture.timber_monuments import builder


def test_four_tunnels():
    parts = list(h.crossing())
    beams = [m for r,m in parts if r=='drawGirder']
    keys = [m for r,m in parts if r=='drawKey']
    forks = [m for r,m in parts if r=='fork']
    assert len(beams)==2 and all(m.is_volume and m.euler_number==-2 for m in beams)
    def seated():
        if len(keys)!=4:
            return False
        for m in beams+forks:
            for v in m.vertices[np.isclose(abs(m.vertices[:,1]-6.2),.12)]:
                if not any(
                           (np.isclose(k.bounds[:,0],v[0]).any() and
                            np.isclose(k.bounds[:,1],v[1]).any() and
                            k.bounds[0,2]<v[2]<k.bounds[1,2]) for k in keys):
                    return False
        return True
    assert seated()
    keys[1].apply_translation([0,0,.22])
    assert not seated()
    keys.pop(1)
    assert not seated()


def test_lift():
    with pytest.raises(ValueError):
        list(h.crossing(lift=1))
    parts = [(r,m.bounds.copy()) for r,m in h.crossing(unlocked=True,lift=1)]
    assert not any(r=='drawKey' for r,_ in parts)
    beds = [b for r,b in parts if r=='bed']
    assert len(beds)==2 and sum(r=="drawGirder" for r,_ in parts)==2
    assert min(b[0,1] for r,b in parts if r=="drawGirder") > max(b[1,1] for r,b in parts if r=="fork")
    def rests():
        return all(np.isclose(b[1,1]+1,g[0,1]) and b[0,2]<g[0,2]<g[1,2]<b[1,2]
                   and min(g[1,0],b[1,0])-max(g[0,0],b[0,0])>1.59
                   for b in beds for r,g in parts if r=='drawGirder')
    assert rests()
    beds[0][:,1] -= .1
    assert not rests()


def test_crossing_lane():
    parts = [(r,m.bounds.copy()) for r,m in builder('hikone')()]
    deck = [b for r,b in parts if r=='span']
    assert len(deck)==72 and np.allclose([b[0,0] for b in deck],18+np.arange(72)/4)
    def clear():
        return not any(np.all(b[0]<[49,9.1,.7]) and np.all(b[1]>[9,7.001,-.7]) for _,b in parts)
    assert clear()
    deck[30][:,1] += .15
    assert not clear()
