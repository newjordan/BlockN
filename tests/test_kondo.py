"""Geometry checks against actual stock, including destructive substitutions."""
from collections import defaultdict

import numpy as np
import pytest

from core.architecture.kondo import members, screens


@pytest.fixture(scope='module')
def hall():
    stock = defaultdict(list)
    for role, mesh in members():
        stock[role].append(mesh.bounds)
    return stock


def bearings(loads, seats, minimum=1):
    low, high = np.array(seats).transpose(1, 0, 2)
    for a, b in loads:
        overlap = np.minimum(b, high)-np.maximum(a, low)
        if np.count_nonzero((overlap[:,0] > .01) & (overlap[:,2] > .01)
                            & np.isclose(a[1], high[:,1])) < minimum:
            return False
    return True


def test_ceiling_and_missing_carrier(hall):
    assert len(hall['gilt']) == len(hall['boss']) == 240
    assert bearings(hall['carrier'], hall['column']+hall['hashira'], 6)
    assert bearings(hall['rib'], hall['carrier'], 2)
    assert bearings(hall['gilt'], hall['rib'], 2)
    assert not bearings(hall['rib'], hall['carrier'][1:], 2)
    assert not bearings(hall['gilt'], hall['rib'][1:], 2)


def test_double_roof_and_damaged_truss(hall):
    assert len(hall['column']+hall['hashira']) == 48
    for part, support in [('column','board'), ('hashira','board'), ('makito','masu'),
                          ('hijiki','makito'), ('tie','ari'), ('kingpost','tie'),
                          ('altarleg','dais')]:
        assert bearings(hall[part], hall[support])
    assert bearings(hall['ridgebeam'], hall['kingpost'], 4)
    assert not bearings(hall['ridgebeam'], hall['kingpost'][1:], 4)
    assert bearings(hall['strut'], hall['tie']+hall['sidebeam']+hall['kanawa']+hall['ari'])
    assert bearings(hall['purlin'], hall['strut'], 4)


def clear(stock, a, b):
    low, high = np.asarray(stock).transpose(1, 0, 2)
    return not ((np.minimum(b, high)-np.maximum(a, low)) > 1e-6).all(1).any()


def test_engawa_and_sanctuary_route(hall):
    stock = sum(hall.values(), [])
    for side in (-1,1):
        x, z = 15.5*side, 11.5*side
        assert clear(stock, [x-.9,1.2,-12.4], [x+.9,4,12.4])
        assert clear(stock, [-16.4,1.2,z-.9], [16.4,4,z+.9])
    assert clear(stock, [-.85,1.28,-12.8], [.85,4.6,0])
    assert not clear(stock+[[[-1,1.2,-5],[1,3,-4]]], [-.85,1.28,-12.8], [.85,4.6,0])


@pytest.mark.parametrize('travel', [0, .5, 1])
def test_bypass_aperture(travel):
    leaves = [m.bounds for role,m in screens(travel) if role == 'kick']
    assert len(leaves) == 96
    gap = .9*travel
    assert clear(leaves, [-gap,1.3,-11], [gap,2,-9])
    assert not clear(leaves, [-gap-.1,1.3,-11], [gap+.1,2,-9])
