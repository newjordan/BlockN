import numpy as np
from core.architecture import sansa
from core.architecture.timber_monuments import builder


def test_three_saddles():
    stock = list(sansa.gongpo())
    spine = stock[0][1]
    wings = [m for r,m in stock if r=='wing']
    def fitted():
        return len(wings)==3 and all(
            np.any(np.all(np.isclose(m.vertices,[x,.24,c+z]),axis=1))
            for c,w in zip((.75,0,-.75),wings) for m in (spine,w)
            for x in (-.16,.16) for z in (-.16,.16))
    assert fitted()
    wings[1].apply_translation([0,.1,0])
    assert not fitted()
    wings.pop(1)
    assert not fitted()


def test_suspension():
    parts = [(r,m.bounds.copy()) for r,m in sansa.instruments()]
    cords = [b for r,b in parts if r=='cord']
    beam = next(b for r,b in parts if r=='hanger')
    fish = [b for r,b in parts if r=='moktak']
    def hung():
        return len(cords)==2 and all(np.isclose(b[1,1],beam[0,1]) and
            np.allclose(b.mean(0)[[0,2]],[f[1,0],f.mean(0)[2]]) and np.isclose(b[0,1],top)
            for b,(f,top) in zip(cords,[(fish[1],fish[1][1,1]),(fish[2],fish[3][1,1])]))
    assert hung()
    cords[1][:,0] += .3
    assert not hung()
    cords.pop()
    assert not hung()


def test_procession():
    parts = [(r,m.bounds.copy()) for r,m in builder('sansa')()]
    assert len(parts)>15000
    assert sum(r=='wing' for r,_ in parts)==216
    assert sum(r=='drum' for r,_ in parts)==3
    def clear():
        return not any(np.all(a<[1.6,4,12]) and np.all(b>[-1.6,.01,-10]) for _,(a,b) in parts)
    assert clear()
    next(b for r,b in parts if r=='beam')[:,1] -= 3
    assert not clear()
