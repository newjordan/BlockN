import numpy as np
from core.architecture import taiyuin
from core.architecture.timber_monuments import builder


def test_complementary_laps():
    arm, yoke, *rest = [m for _,m in taiyuin.dragon()]
    def seated():
        if yoke is None:
            return False
        for m in (arm,yoke):
            lip = m.vertices[np.isclose(m.vertices[:,1],.26)][:,[0,2]]
            if len(lip)!=4 or not np.allclose(np.abs(lip),.22):
                return False
        return all(np.isclose(m.bounds[0,1],yoke.bounds[1,1]) for m in rest[-2:])
    assert seated()
    yoke.apply_translation([.08,0,0])
    assert not seated()
    yoke = None
    assert not seated()


def test_stair_runs():
    stairs = [m.bounds.copy() for r,m in taiyuin.ascent(8) if r=='step']
    def climbs():
        return len(stairs)==40 and all(np.allclose(b, [[-4,8,i*.4],[4,8.2+.2*i,.4*(i+1)]])
                                       for i,b in enumerate(stairs))
    assert climbs()
    stairs[31][:,1] += .2
    assert not climbs()
    stairs.pop(31)
    assert not climbs()


def test_procession():
    parts = [(r,m.bounds.copy()) for r,m in builder('taiyuin')()]
    assert len(parts)>30000
    assert sum(r=='dragon' for r,_ in parts)==48
    assert sum(r=='mast' for r,_ in parts)==8
    def clear():
        return not any(np.all(a<[2,12,62]) and np.all(b>[-2,8.001,31]) for _,(a,b) in parts)
    assert clear()
    next(b for r,b in parts if r=='mast')[:,0] += 12.6
    assert not clear()
