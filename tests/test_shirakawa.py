import numpy as np
import pytest
from core.architecture.shirakawa import farmhouse


@pytest.fixture(scope='module')
def stock():
    parts = {}
    for role, mesh in farmhouse(5):
        parts.setdefault(role, []).append(mesh)
    return parts


def test_heel_seats(stock):
    def seated(shoes):
        seats = {tuple(p.round(6)) for m in shoes for p in m.vertices if p[1]>4}
        for blade in stock['blade']:
            for x,y,z in blade.vertices:
                if abs(x)>5 and y<4.1 and tuple(np.round([x,y,z],6)) not in seats:
                    return False
        return True
    assert len(stock['blade']) == 22
    assert seated(stock['shoe'])
    assert not seated(stock['shoe'][1:])
    assert len(stock['kusabi']) == 44


def test_three_turn_bindings(stock):
    def bound(ropes):
        centers = np.array([m.bounds.mean(0) for m in ropes])
        for collar in stock['collar']:
            x,y,z = collar.bounds[1] - [.32,.16,.26]
            for side in (-1,1):
                local = centers[(abs(centers-[x*side,y,z])<[.11,.55,.35]).all(1)]
                if len(local)!=12 or not np.allclose(np.sort(local[:,0]),
                        np.repeat(side*x+np.array([-.064,0,.064]),4)):
                    return False
        return True
    assert bound(stock['rope'])
    assert not bound(stock['rope'][:75]+stock['rope'][76:])


def test_ladder_wells(stock):
    def clear(boards):
        a,b = np.array([m.bounds for m in boards]).transpose(1,0,2)
        return not (np.minimum(b,[.48,11,2.2])-np.maximum(a,[-.48,0,.4])>1e-7).all(1).any()
    assert clear(stock['board'])
    blocker = stock['board'][0].copy()
    blocker.apply_translation([-blocker.bounds.mean(0)[0],0,0])
    assert not clear(stock['board']+[blocker])
    assert len(stock['tray']) == 120
