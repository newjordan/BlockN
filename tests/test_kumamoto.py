import numpy as np
from core.architecture import kumamoto as k
from core.architecture.timber_monuments import builder


def test_double_dovetail():
    bed,lance = [m for _,m in k.pair(0)]
    def seated():
        if lance is None:
            return False
        seam = bed.vertices[bed.vertices[:,1]>7.3]
        return len(seam)==20 and all(np.any(np.all(np.isclose(p,lance.vertices),axis=1)) for p in seam)
    assert seated()
    lance.apply_translation([0,0,.14])
    assert not seated()
    lance = None
    assert not seated()


def test_captive_leaf():
    for travel in np.linspace(0,1.4,8):
        parts = [(r,m.bounds.copy()) for r,m in k.bay(0,travel)]
        arms = [b for r,b in parts if r=='lance']
        runners = [b for r,b in parts if r=='runner']
        leaves = [b for r,b in parts if r=='leaf']
        def captured():
            return len(leaves)==7 and all(np.isclose(a[1,1],b[0,1]) and
                np.isclose(min(a[1,0],b[1,0])-max(a[0,0],b[0,0]),.09) and
                (b[1,0]<c[0,0] or b[0,0]>c[1,0]) and c[0,2]<=b[0,2]<b[1,2]<=c[1,2]
                for a,c in zip(arms,runners) for b in leaves)
        assert captured()
        leaves[2][:,0] += .04
        assert not captured()
        leaves.pop()
        assert not captured()


def test_open_drops_and_link():
    parts = [(r,m.bounds.copy()) for r,m in builder('kumamoto')()]
    assert sum(r=='soot' for r,_ in parts)>500
    def clear(lo,hi):
        return not any(np.all(b[0]<hi) and np.all(b[1]>lo) for _,b in parts)
    for x in (-5.6,5.6):
        assert clear([x-.7,0,-15.39],[x+.7,9.5,-14.01])
    for y in (7,11):
        assert clear([8,y+.001,-.75],[27,y+2.2,.75])
    next(b for r,b in parts if r=='leaf')[:,2] -= 1.4
    assert not clear([-6.3,0,-15.39],[-4.9,9.5,-14.01])
