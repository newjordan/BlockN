"""Check the sloping support chain and both directions of the nuki grid."""
from collections import defaultdict

import numpy as np
import pytest

from core.architecture.butai import scaffold


@pytest.fixture(scope='module')
def stock():
    groups = defaultdict(list)
    for role, mesh in scaffold():
        groups[role].append(mesh)
    return groups


def test_open_mortises(stock):
    assert len(stock['mast']) == 77
    for mast in stock['mast']:
        h = mast.extents[1]
        holes = 2 * (1 + round((h-1.58)/2.5))
        assert mast.is_volume and mast.body_count == 1
        assert mast.euler_number == 2-2*holes
        assert mast.volume == pytest.approx(.36*h - holes*.6*.2*.4)


def test_complete_grid(stock):
    def locked(parts):
        ties = {r:np.array([m.bounds for m in parts[r]]) for r in ('long','cross')}
        keys = np.array([m.bounds.mean(0) for m in parts['kusabi']])
        for mast in parts['mast']:
            x,_,z = mast.bounds.mean(0)
            levels = np.unique(mast.vertices[:,1])[1:-1:2]
            for i,y in enumerate(levels):
                beams = ties['long' if i%2 else 'cross']
                seat = np.array([x,y,z])
                if not np.any(np.all((beams[:,0]<=seat+1e-8) &
                                     (beams[:,1]>=seat+[0,.299,0]),axis=1)):
                    return False
                if np.sum(np.linalg.norm(keys-seat-[0,.35,0],axis=1)<.05) != 2:
                    return False
        return True
    assert locked(stock)
    for role in ('long','cross','kusabi'):
        assert not locked({**stock, role:stock[role][1:]})


def test_deck_to_hillside(stock):
    chain = 'deck outrigger girder daito mast soseki bench'.split()
    def bearing(above,below,expected):
        lower = np.array([m.bounds for m in below])
        for m in above:
            lo,hi = m.bounds
            overlap = np.minimum(lower[:,1],hi)-np.maximum(lower[:,0],lo)
            if np.count_nonzero((abs(lower[:,1,1]-lo[1])<1e-8) & (overlap[:,0]>.05) & (overlap[:,2]>.05)) != expected:
                return False
        return True
    for a,b,n in zip(chain,chain[1:],(56,7,11,1,1,1)):
        assert bearing(stock[a],stock[b],n)
        if b in ('mast','soseki','girder','daito'):
            assert not bearing(stock[a],stock[b][:-1],n)
