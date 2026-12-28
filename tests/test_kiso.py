import numpy as np
from core.architecture.kiso import track, tower, lifts, portal, block, R


def test_running_edges():
    heads = [m for i in range(-20,20) for r,m in track(i)
             if r=='steel' and m.bounds[1,1]>.72]
    def continuous():
        v = np.vstack([m.vertices for m in heads])
        radius = np.hypot(v[:,0]+R,v[:,2])-R
        assert np.allclose(np.unique(radius.round(5)),[-.481,-.381,.381,.481])
        _,counts = np.unique(v.round(7),axis=0,return_counts=True)
        return sum(counts==1)==16 and max(counts)==2
    assert len(heads)==480 and continuous()
    heads.pop(33)
    assert not continuous()


def test_stack():
    for i in (0,4,8,12,16,20):
        parts = list(tower(i))
        def supported():
            for r,m in parts:
                if r not in ('cap','hashira'):
                    continue
                seats = sum(1 for t,n in parts if t in ('cap','hashira','ishi') and
                            abs(n.bounds[1,1]-m.bounds[0,1])<1e-7 and
                            min(np.minimum(n.bounds[1],m.bounds[1])[::2]-
                                np.maximum(n.bounds[0],m.bounds[0])[::2])>0)
                if seats!=(2 if r=='cap' else 1):
                    return False
            return True
        assert supported() and sum(r=='cap' for r,_ in parts)==lifts(i)
        for role in ('hashira','ishi'):
            p = next(p for p in parts if p[0]==role)
            parts.remove(p)
            assert not supported()
            parts.append(p)


def test_loading_gauge():
    stock = list(portal())
    def clear():
        return all(min(np.minimum(m.bounds[1],[1.2,3.7,.5])-
                       np.maximum(m.bounds[0],[-1.2,.73,-.5]))<=0 for _,m in stock)
    assert clear()
    stock.append(('fallen tie',block(-2,2,3.6,3.8,-.2,.2)))
    assert not clear()
