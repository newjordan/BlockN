import numpy as np
import pytest
from core.architecture.sutragura import hoist, carrier, block
from core.architecture.timber_monuments import builder


def test_mortise():
    parts = list(carrier(0))
    posts = [m for r,m in parts if r=='hashira']
    keys = [m for r,m in parts if r=='kusabi']
    tie = next(m for r,m in parts if r=='nuki')
    def fitted():
        for i,p in enumerate(posts):
            cavity = p.vertices[8:]
            pair = keys[i*2:i*2+2]
            if len(pair)!=2 or not all(np.allclose(k.bounds[:,::2],p.bounds[:,::2]+[[0,.1],[0,-.1]]) for k in pair):
                return False
            if not np.isclose(sum(k.volume for k in pair)+.4*.2*tie.extents[1],np.prod(np.ptp(cavity,axis=0))):
                return False
        return True
    assert fitted()
    keys[1].apply_translation([.02,0,0])
    assert not fitted()
    keys[1].apply_translation([-.02,0,0])
    assert fitted()
    keys.pop()
    assert not fitted()


def test_chain():
    for n in (21,91,93):
        parts = list(hoist(n))
        rings = [m for r,m in parts if r=='chain']
        pins = [m for r,m in parts if r=='pin']
        def taut():
            centers = np.array([m.bounds.mean(0) for m in rings])
            return (np.allclose(np.diff(centers,axis=0),[0,-.16,0]) and
                    np.allclose(centers[[-1,0],1],[pins[0].bounds.mean(0)[1]+.04,18.36]) and
                    all(m.extents[2*(i%2)]<.041 for i,m in enumerate(rings)))
        assert taut()
        rings[9].apply_translation([0,.03,0])
        assert not taut()
        rings.pop(9)
        assert not taut()
    with pytest.raises(ValueError):
        list(hoist(22))


def test_clearance():
    parts = [(r,m.bounds) for r,m in builder('sutragura')()]
    assert len(parts)>18000
    assert sum(r=='tread' for r,_ in parts)==128
    assert sum(r=='case' for r,_ in parts)==3360
    moving = {k for k,_ in hoist(21)}
    def clear():
        return not any(np.all(lo<[2.87,16,2.96]) and np.all(hi>[-2.87,1,1.34])
                       for r,(lo,hi) in parts if r not in moving)
    assert clear()
    parts.append(('beam',block(-5,5,8,9,2,3).bounds))
    assert not clear()
