import numpy as np
from core.architecture import zendo
from core.architecture.timber_monuments import builder


def test_clevis_registration():
    parts = list(zendo.unpan())
    def engaged():
        pins = [m for r,m in parts if r=='pin']
        for pin in pins:
            a,b = pin.bounds
            holes = []
            for role,m in parts:
                if role in ('ear','fork') and abs(m.centroid[0]-pin.centroid[0])<.2:
                    if not (a[2]<m.bounds[0,2]<m.bounds[1,2]<b[2]):
                        return False
                    for point in pin.vertices[:,:2]:
                        if not np.any(np.linalg.norm(m.vertices[:,:2]-point,axis=1)<1e-7):
                            return False
                    holes.append((m.bounds[0,2],role))
            if [r for _,r in sorted(holes)]!=['fork','ear','fork']:
                return False
        return len(pins)==2
    assert engaged()
    pin = next(m for r,m in parts if r=='pin')
    pin.apply_translation([0,.01,0])
    assert not engaged()
    pin.apply_translation([0,-.01,0])
    parts.pop(0)
    assert not engaged()


def test_platform_bearings():
    for side in (-1,1):
        parts = [(r,m.bounds) for r,m in zendo.tan(side)]
        runners = [b for r,b in parts if r=='runner']
        legs = [b for r,b in parts if r=='leg']
        def supported():
            return len(runners)==4 and all(sum(np.isclose(l[1,1],b[0,1]) and
                np.all(l[0,::2]>=b[0,::2]) and np.all(l[1,::2]<=b[1,::2])
                for l in legs)==11 for b in runners)
        assert supported()
        legs.pop()
        assert not supported()


def test_aisle():
    bounds = np.array([m.bounds for r,m in builder('zendo')()])
    def clear(boxes):
        return not np.any(np.all((boxes[:,0]<[3,3.3,10]) & (boxes[:,1]>[-3,1,-12.2]),axis=1))
    assert clear(bounds)
    bounds[0,1,1] = 1.3
    assert not clear(bounds)
