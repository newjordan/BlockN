import numpy as np
from core.architecture.masugata import moat_bridge, forecourt, block, jokamachi, place
from core.architecture.tenshukaku import ishigaki


def test_six_spans():
    parts = {}
    for role, mesh in moat_bridge():
        assert mesh.is_volume
        parts.setdefault(role, []).append(mesh.bounds)
    assert len(parts['kusabi']) == 20
    for upper, lower, count in [('hashira', 'pad', 1), ('capbeam', 'hashira', 2),
                                ('stringer', 'capbeam', 3), ('stringer', 'abutment', 1),
                                ('plank', 'stringer', 5), ('handrail', 'newel', 13)]:
        def intact(bearings):
            return all(sum(abs(lo[1]-b[1]) < 1e-7 and
                           min((np.minimum(hi,b)-np.maximum(lo,a))[::2]) > .01
                           for a,b in bearings) == count for lo,hi in parts[upper])
        assert intact(parts[lower])
        assert not intact(parts[lower][1:])


def test_dogleg():
    # From market watch gate up to the first riser of the keep.
    parts = list(forecourt()) + list(place(jokamachi.canal(),16,-104))
    parts += list(place(jokamachi.yaguramon(),16,-86))
    end = min(m.bounds[0,2] for r,m in ishigaki() if r == 'approach')
    bounds = np.array([m.bounds for _,m in parts])

    def walkable(stock):
        lo, hi = stock.transpose(1,0,2)
        for a,b,c,d,axis in [(15,17,-90,-31,2), (-1,17,-33,-31,0), (-1,1,-33,end,2)]:
            overlap = np.minimum(hi,[b,2.3,d])-np.maximum(lo,[a,0,c])
            if np.any((overlap>1e-7).all(1)):
                return False
            cross = 2-axis
            floor = (abs(hi[:,1])<1e-7) & (overlap[:,cross]>=2-1e-7)
            cursor = a if axis == 0 else c
            for left,right in sorted(stock[floor,:,axis].tolist()):
                if left <= cursor+1e-7:
                    cursor = max(cursor,right)
            if cursor < (b if axis == 0 else d)-1e-7:
                return False
        return True

    assert walkable(bounds)
    missing = next(i for i,(role,_) in enumerate(parts) if role=='plank')
    assert not walkable(np.delete(bounds, missing, axis=0))
    assert not walkable(np.vstack([bounds, [block(7,8,0,3,-34,-30).bounds]]))
