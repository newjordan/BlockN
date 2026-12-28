import numpy as np
from core.architecture.kiba import rack, derrick, basin, block


def test_sticker_bearings():
    parts = list(rack())
    boards = np.array([m.bounds for r,m in parts if r in ('pine','cedar')])
    seats = [m.bounds for r,m in parts if r=='sticker']
    def supported():
        b = np.array(seats)
        gap = boards[:,None,0,1]-b[:,1,1]
        overlap = np.minimum(boards[:,None,1],b[:,1])-np.maximum(boards[:,None,0],b[:,0])
        return np.all(((abs(gap)<1e-7)&(overlap[:,:,0]>0)&(overlap[:,:,2]>0)).sum(1)==4)
    assert len(boards)==180 and supported()
    seats.pop(13)
    assert not supported()


def test_pen_links():
    parts = list(basin())
    pins = [m.bounds for r,m in parts if r=='pin']
    def linked():
        b = np.array(pins)
        for role,m in parts:
            if role in ('boom','gate'):
                overlap = np.minimum(b[:,1],m.bounds[1])-np.maximum(b[:,0],m.bounds[0])
                if (overlap.min(1)>0).sum()!=2:
                    return False
        return True
    assert linked()
    pins.pop(10)
    assert not linked()


def test_hoist_envelope():
    parts = list(derrick())
    load = next(m.bounds.copy() for r,m in parts if r=='load')
    load[0,1],load[1,1] = -2,4.5
    def clear():
        return all(min(np.minimum(load[1],m.bounds[1])-np.maximum(load[0],m.bounds[0]))<=0
                   for r,m in parts if r not in ('load','rope','sling'))
    assert clear()
    parts.append(('snag',block(3,4,4,5,-9,-8)))
    assert not clear()
