import numpy as np
from core.architecture import matsumoto as k
from core.architecture.timber_monuments import builder


def test_hook_seats():
    a,b,c,d = [m for _,m in k.hooks()]
    def locked():
        if b is None:
            return False
        for beam in (b,d):
            seam = beam.vertices[beam.vertices[:,1]<10.59,1:]
            for end in (a,c):
                if not all(np.any(np.all(np.isclose(end.vertices[:,1:],p),axis=1)) for p in seam):
                    return False
        return True
    assert locked() and all(m.is_volume for m in (a,b,c,d))
    b.apply_translation([0,0,.05])
    assert not locked()
    b = None
    assert not locked()


def test_bearings():
    parts = [(r,m.bounds.copy()) for r,m in k.pavilion()]
    posts = [b for r,b in parts if r=='stilt']
    def supported():
        return len(posts)==15 and all(any(np.isclose(p[1,1],b[0,1]) and
            np.all(p[0,::2]>=b[0,::2]) and np.all(p[1,::2]<=b[1,::2])
            for r,b in parts if r in ('girder','sleeperHook')) for p in posts)
    assert supported()
    posts[4][:,1] -= .1
    assert not supported()


def test_patrol_to_moon_deck():
    parts = [(r,m.bounds.copy()) for r,m in builder('matsumoto')()]
    def clear(lo,hi):
        return not any(np.all(b[0]<hi) and np.all(b[1]>lo) for _,b in parts)
    assert clear([8,11.001,-.7],[32,13.1,.7])
    assert clear([31.3,11.001,-23.5],[32.7,13.1,0])
    walk = [b for r,b in parts if r=='walk' and b[0,0]>30]
    assert len(walk)==29 and np.allclose([b[0,2] for b in walk],np.arange(29)*.2-12)
    walk[4][:,1] += .2
    assert not clear([31.3,11.001,-23.5],[32.7,13.1,0])
