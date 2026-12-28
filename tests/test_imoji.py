import numpy as np
import pytest
from core.architecture.imoji import truck, bridge, crab
from core.architecture.timber_monuments import builder


def test_captured_wheels():
    parts = list(truck())
    assert all(m.is_volume for _,m in parts)
    def locked():
        for s in (-1,1):
            collar, = [m for r,m in parts if r=='collar' and m.centroid[2]*s>0]
            keys = [m for r,m in parts if r=='cotter' and m.centroid[2]*s>0]
            if len(keys)!=1 or not np.allclose(keys[0].bounds,
                    [[-.06648,24.18,min(3.1*s,3.26*s)],[.06648,25,max(3.1*s,3.26*s)]]):
                return False
            if not np.isclose(max(collar.vertices[:,2]*s),min(keys[0].vertices[:,2]*s)):
                return False
        return True
    assert locked()
    key = next(p for p in parts if p[0]=='cotter')
    key[1].apply_translation([0,0,.12])
    assert not locked()
    parts.remove(key)
    assert not locked()


def test_contact():
    rails = [m.bounds.copy() for r,m in bridge() if r=='chord' and m.centroid[1]>23]
    wheels = [m.bounds for r,m in crab() if r=='felloe']
    def seated():
        for x in (-1.8,1.8):
            for lo,hi in rails:
                faces = [b for b in wheels if abs(b[0,0]-x)<1 and lo[2]<=b[0,2]<b[1,2]<=hi[2]]
                if len(faces)!=32 or not np.isclose(min(b[0,1] for b in faces),hi[1]):
                    return False
        return len(rails)==2
    assert seated()
    rails[0][:,1] -= .2
    assert not seated()


def test_travel():
    build = builder('imoji')
    with pytest.raises(ValueError):
        next(build(11))
    parts = [(r,m.bounds) for r,m in build(10)]
    assert len(parts)>10000
    load = np.array([b for r,b in parts if r in ('bronze','boss','target')])
    lo,hi = load[:,0].min(0),load[:,1].max(0)
    def clear():
        return not any(np.all(a<hi) and np.all(b>lo) for r,(a,b) in parts
                       if r in ('pier','tie','kawara','mould','chord'))
    assert clear()
    lo[0] += 1.5
    hi[0] += 1.5
    assert not clear()
