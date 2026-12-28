import numpy as np
import pytest
from core.architecture.ito import line_set, block
from core.architecture.timber_monuments import builder


def test_pin_fit():
    parts = list(line_set(5,12))
    pins = [m for r,m in parts if r=='axle']
    sockets = [m for r,m in parts if r=='bearing']
    def seated():
        if len(sockets)!=8 or len(pins)!=4:
            return False
        for i,seat in enumerate(sockets):
            pin = pins[i//2]
            center = pin.bounds.mean(0)[:2]
            radius = np.linalg.norm(seat.vertices[:,:2]-center,axis=1)
            if not (np.isclose(radius,pin.extents[0]/2).sum()==64 and
                    pin.bounds[0,2]<seat.bounds[0,2]<seat.bounds[1,2]<pin.bounds[1,2]):
                return False
        return True
    assert seated()
    pins[2].apply_translation([.03,0,0])
    assert not seated()
    pins[2].apply_translation([-.03,0,0])
    assert seated()
    sockets.pop()
    assert not seated()


def test_purchase():
    for h in (9,13,17):
        parts = list(line_set(5,h))
        ropes = [m for r,m in parts if r=='cord']
        def taut():
            return all(np.isclose(sum(m.extents[1] for m in ropes[i+1:i+3]),12)
                       for i in (0,3))
        assert taut()
        ropes[1].vertices[:,1] *= .95
        assert not taut()
    with pytest.raises(ValueError):
        list(line_set(5,18))


def test_stage_and_fly_clearance():
    parts = [(r,m.bounds.copy()) for r,m in builder('ito')()]
    assert len(parts)>10000
    for role,n in [('roller',24),('seri',2),('partition',108),('flybar',12),('drum',48)]:
        assert sum(r==role for r,_ in parts)==n
    def clear():
        return not any(np.all(lo<[7,17,16.1]) and np.all(hi>[-7,8.8,4.9])
                       for r,(lo,hi) in parts if r not in ('flybar','cord'))
    assert clear()
    parts.append(('tie',block(-10,10,11,12,9,10).bounds))
    assert not clear()
