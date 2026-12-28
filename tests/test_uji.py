import numpy as np
from core.architecture import uji
from core.architecture.timber_monuments import builder


def test_housings_on_pitch():
    parts = list(uji.bridge())
    ribs = [m for r,m in parts if r=='archrib']
    keys = [m for r,m in parts if r=='saddle']

    def seated():
        for key in keys:
            near = [m for m in ribs if abs(m.centroid[0]-key.centroid[0])<2]
            if len(near)!=4:
                return False
            for m in near:
                if not key.bounds[0,2]<m.bounds[0,2]<m.bounds[1,2]<key.bounds[1,2]:
                    return False
                for v in key.vertices[:,:2]:
                    if not np.any(np.linalg.norm(m.vertices[:,:2]-v,axis=1)<1e-7):
                        return False
        return len(keys)==8
    assert seated()
    keys[3].apply_translation([.04,0,0])
    assert not seated()
    keys[3].apply_translation([-.04,0,0])
    ribs.pop()
    assert not seated()


def test_springers():
    parts = list(uji.bridge())
    caps = [m for r,m in parts if r=='springer']
    piles = [m.bounds for r,m in parts if r=='pile']

    def supported():
        return len(caps)==6 and all(sum(np.isclose(p[1,1],m.bounds[0,1]) and
            p[0,0]<=m.bounds[0,0] and p[1,0]>=m.bounds[1,0] for p in piles)==2 for m in caps)
    assert supported()
    piles.pop()
    assert not supported()


def test_bridge_clearance():
    boxes = np.array([m.bounds for _,m in builder('uji')()])
    def navigable():
        return all(not np.any(np.all((boxes[:,0]<[x+5,1.7,5]) &
            (boxes[:,1]>[x-5,-.99,-5]),axis=1)) for x in (-32.8,32.8))
    assert navigable()
    boxes[0,1,1] = 0
    assert not navigable()
