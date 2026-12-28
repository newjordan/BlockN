from collections import Counter
from itertools import combinations
import numpy as np
import pytest
from core.architecture.khiva import foot, column, well
from core.architecture.timber_monuments import builder


def closed(parts):
    bounds = np.array([m.bounds for m in parts])
    if not np.allclose([bounds[:,0].min(0),bounds[:,1].max(0)],
                       [[-.38,8.16,-.38],[.38,8.7,.38]]):
        return False
    return all(np.min(np.minimum(a[1],b[1])-np.maximum(a[0],b[0]))<1e-9
               for a,b in combinations(bounds,2))


@pytest.mark.parametrize('piece',range(10))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_socket_damage(piece,shift):
    parts = [m for _,m in foot(12)][:-1]
    assert closed(parts)
    parts[piece].apply_translation(shift)
    assert not closed(parts)


def test_index_and_volume():
    parts = [m for _,m in foot(12)][:-1]
    assert sum(m.volume for m in parts)==pytest.approx(.76**2*.54)
    parts[4].vertices[:,[0,2]] *= -1
    assert not closed(parts)


def test_bearings():
    spine = [m for role,m in column() if role in ('ishi','walnut','bolster')]
    assert all(m.is_volume for m in spine)
    assert np.allclose([m.bounds[1,1] for m in spine],[m.bounds[0,1] for m in spine[1:]]+[7.1])
    for big in (False,True):
        stock = list(well(big))
        rings = [m for role,m in stock if role in ('gold','azure')]
        y = next(m.bounds[1,1] for role,m in stock if role=='standard')
        for i in range(9):
            layer = rings[4*i:4*i+4]
            assert all(np.allclose(m.bounds[:,1],[y,y+.44]) for m in layer)
            y += .44


def test_forest():
    counts = Counter(role for role,_ in builder('khiva')())
    assert counts['walnut']==252 and counts['bolster']==1008
    assert counts['pilot']==68 and counts['azure']==240 and counts['deck']==3960
