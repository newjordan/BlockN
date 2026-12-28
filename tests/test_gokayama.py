import numpy as np
from core.architecture import gokayama as g
from core.architecture.timber_monuments import builder


def test_bound_crossing():
    parts = list(g.frame(0))
    blade = [m for r,m in parts if r=='blade'][1]
    collar = [m for r,m in parts if r=='collar'][2]
    bands = [m for r,m in parts if r=='hemp'][15:18]
    def tight():
        if len(bands)!=3:
            return False
        for m in bands:
            x,y,z = m.vertices[[0,1,2,3,8,9,10,11]].T
            if not (m.is_volume and m.euler_number==0 and
                    np.isclose(z.min(),blade.bounds[0,2]) and
                    np.isclose(z.max(),collar.bounds[1,2]) and
                    np.allclose(abs(y+2*x-24.5),.4)):
                return False
        return True
    assert tight()
    bands[0].apply_translation([0,.04,0])
    assert not tight()
    bands.pop(0)
    assert not tight()


def test_suspension():
    cords = [m.bounds.copy() for r,m in g.nursery(4.1,14.1,3) if r=='cord']
    beams = [m.bounds for z in (3,6) for r,m in g.frame(z) if r=='collar']
    def hanging():
        return len(cords)==4 and all(any(np.isclose(c[1,1],b[0,1]) and
            np.all(c[0,::2]>=b[0,::2]) and np.all(c[1,::2]<=b[1,::2]) for b in beams) for c in cords)
    assert hanging()
    cords[-1][:,2] += .2
    assert not hanging()
    cords.pop()
    assert not hanging()


def test_loft_access():
    parts = [(r,m.bounds.copy()) for r,m in builder('gokayama')()]
    assert sum(r=='bamboo' for r,_ in parts)==56*4*19
    assert sum(r=='ladder' for r,_ in parts)==10
    def clear():
        return not any(np.all(a<[1.94,19.6,2.55]) and np.all(b>[.86,.01,.75]) for _,(a,b) in parts)
    assert clear()
    parts.append(('jam',g.block(1,2,7.9,8,1,2).bounds))
    assert not clear()
