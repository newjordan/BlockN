import numpy as np
from core.architecture.enden import rack, kiln, block


def test_screen_bearings():
    parts = [(r,m.bounds) for r,m in rack() if r in ('bamboo','runner')]
    rails = [b for r,b in parts if r=='runner']
    screens = [b for r,b in parts if r=='bamboo']
    assert len(screens)==576
    def supported():
        a,b = np.array(rails).transpose(1,0,2)
        for lo,hi in screens:
            if np.count_nonzero(np.isclose(b[:,1],lo[1]) & (a[:,0]>lo[0]) &
                                (b[:,0]<hi[0]) & (a[:,2]<lo[2]) & (b[:,2]>hi[2]))!=5:
                return False
        return True
    assert supported()
    rails.pop(31)
    assert not supported()


def test_distribution_slots():
    parts = [(r,m.bounds) for r,m in rack() if r in ('sole','plug','cheek')]
    def openings():
        for x in (-1,1):
            intervals = sorted((a[2],b[2]) for _,(a,b) in parts if a[0]<x<b[0])
            ends = [b for a,b in intervals]
            starts = [a for a,b in intervals]+[18]
            if len(ends)!=72 or starts[0]!=-18 or not np.allclose(np.diff([ends,starts[1:]],axis=0),.06):
                return False
        return True
    assert openings()
    parts.append(('debris',block(.94,1.06,12.58,12.66,-17.56,-17.5).bounds))
    assert not openings()
    parts.pop()
    parts.pop(next(i for i,(r,b) in enumerate(parts) if r=='plug'))
    assert not openings()


def test_pan_seat_area():
    parts = list(kiln(0))
    pan = next(m.bounds for r,m in parts if r=='pan')
    seats = [m.bounds for r,m in parts if r=='clay' and np.isclose(m.bounds[1,1],pan[0,1])]
    def area():
        return sum(np.prod((np.minimum(b,pan[1])-np.maximum(a,pan[0]))[::2]) for a,b in seats)
    assert np.isclose(area(),2*.87*3+5.8*.5)
    seats.pop(2)
    assert area()<8
