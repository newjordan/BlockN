import numpy as np
from core.architecture.nagoya import stair
from core.architecture.timber_monuments import builder


def test_facets_and_bearing():
    pin,*fans = [m for k,m in stair() if k in ('spindle','fan')]
    def fits():
        xy = pin.vertices[:,[0,2]]
        return len(fans)==100 and all(m.is_volume and
            np.allclose(m.bounds[:,1],[3+.2*i,3.2+.2*i]) and
            all(np.min(np.linalg.norm(xy-p,axis=1))<1e-7 for p in m.vertices[:20,[0,2]])
            for i,m in enumerate(fans))
    assert fits()
    pin.apply_translation([.02,0,0])
    assert not fits()
    pin.apply_translation([-.02,0,0])
    fans.pop(14)
    assert not fits()


def test_winding():
    fans = [m.vertices.copy() for k,m in stair() if k=='fan']
    def aligned():
        return all(np.allclose(a[[63,83]],b[[20,40]]) for a,b in zip(fans,fans[1:]))
    assert aligned()
    fans[19][:,1] += .04
    assert not aligned()


def test_palace():
    stock = [(k,m.bounds) for k,m in builder('nagoya')()]
    assert len(stock)>10000 and sum(k=='gold' and b[0,1]>31 for k,b in stock)==2
    assert sum(k=='blade' for k,b in stock)==20
    for x in (-10,10):
        assert not any(np.all(lo<[x+.1,9.2,.9]) and np.all(hi>[x-.1,7.001,-.9]) for k,(lo,hi) in stock)
    beams = [b.copy() for k,b in stock if k=='spearbeam']
    def seated():
        return len(beams)==22 and all(np.allclose(b[:,1],[6.64,6.88]) for b in beams)
    assert seated()
    beams[3][:,1] += .08
    assert not seated()
