import numpy as np
from core.architecture import inuyama
from core.architecture.timber_monuments import builder


def test_wedge_seats():
    shoe, brace, wedge, rib = [m for _,m in inuyama.knee(9)]
    def engaged():
        if wedge is None or not np.isclose(shoe.bounds[1,1],brace.bounds[0,1]):
            return False
        for p in wedge.vertices:
            host = rib if p[1]>7.1 else brace
            if not np.any(np.all(np.isclose(host.vertices[:,1:],p[1:]),axis=1)):
                return False
        return True
    assert engaged()
    wedge.apply_translation([0,0,.1])
    assert not engaged()
    wedge.apply_translation([0,0,-.1])
    assert engaged()
    wedge = None
    assert not engaged()


def test_split_levels():
    parts = [(r,m.bounds.copy()) for r,m in builder('inuyama')()]
    assert sum(r=='raker' for r,_ in parts)==10
    stairs = [b for r,b in parts if r=='descent']
    def clear():
        return np.allclose([b[1,1] for b in stairs],np.arange(1,9)*.2+1.4) and all(
            not (np.all(b[0]<[-3.51,5,.9]) and np.all(b[1]>[-7,1.401,-.9]))
            for r,b in parts if r!='descent')
    assert clear()
    stairs[3][:,1] += .2
    assert not clear()
    def access():
        return not any(np.all(b[0]<[.85,9.65,13.5]) and np.all(b[1]>[-.85,7.601,6.9]) for _,b in parts)
    assert access()
    next(b for r,b in parts if r=='walk')[:,1] += .3
    assert not access()


def test_deck_bearings():
    parts = list(inuyama.galleries())
    ribs = [m.bounds for r,m in parts if r=='rib']
    boards = [m.bounds.copy() for r,m in parts if r=='walk']
    def supported():
        return len(boards)==34 and all(np.isclose(b[0,1],a[1,1]) and a[0,2]<=b[0,2] and a[1,2]>=b[1,2]
                                      for a in ribs for b in boards)
    assert supported()
    boards[8][:,1] += .15
    assert not supported()
