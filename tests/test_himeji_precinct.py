import numpy as np
import pytest
from core.architecture.himeji_precinct import grounds, block, fish


@pytest.fixture(scope='module')
def stock():
    return [(r,m.bounds) for r,m in grounds()]


def test_spiral(stock):
    paths = [(-10,[(46,-76),(46,-42),(-46,-42),(-46,30),(-45,30)]),
             (-5,[(-35,30),(-25,30),(-25,67),(20,67),(20,65)]),
             (0,[(20,55),(20,47),(54,47),(54,-23),(0,-23),(0,-17)])]
    def open_way(boxes):
        lo,hi = np.array(boxes).transpose(1,0,2)
        for y,path in paths:
            for a,b in zip(path,path[1:]):
                start = np.insert(np.minimum(a,b).astype(float),1,y)-[.6,0,.6]
                end = np.insert(np.maximum(a,b).astype(float),1,y)+[.6,2,.6]
                # Stop at first riser.
                if b==(-45,30): end[0]=-45
                if b==(20,65): start[2]=65
                if ((np.minimum(hi,end)-np.maximum(lo,start))>1e-6).all(1).any():
                    return False
        return True
    boxes = [b for _,b in stock]
    assert open_way(boxes)
    assert not open_way(boxes+[block(-32,-31,-5,-3,28,32).bounds])


def test_climb(stock):
    steps = [b for r,b in stock if r=='flight']
    def intact():
        lo,hi = np.array(steps).transpose(1,0,2)
        return (np.allclose(np.diff(np.r_[-10,hi[:,1]]),.2) and
                np.allclose(hi[:24,0],lo[1:25,0]) and np.allclose(lo[25:-1,2],hi[26:,2])
                and np.isclose(hi[-1,1],0))
    assert intact()
    steps.pop(31)
    assert not intact()


def test_bridge_bearings(stock):
    caps = [b for r,b in stock if r in ('capbeam','abutment')]
    def seated():
        return all(any(a[0]<x<b[0] and a[2]<=z<=b[2] and np.isclose(b[1],-10.64)
                       for a,b in caps) for x in range(44,49) for z in range(-76,-51,4))
    assert seated()
    caps.pop(3)
    assert not seated()


def test_forked_finials():
    for s in (-1,1):
        parts = [m for r,m in fish(s) if r=='shachi']
        assert all(m.is_volume for m in parts)
        assert sum(m.bounds[1,1]==33 for m in parts)==2
