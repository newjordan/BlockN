"""Bearing and clearance checks on the generated gate, in metres."""
from collections import defaultdict

import numpy as np
import pytest

from core.architecture.sanmon import members
from core.architecture.kigumi import splice


@pytest.fixture(scope='module')
def gate():
    stock = defaultdict(list)
    for role, mesh in members():
        stock[role].append(mesh.bounds)
    return stock


def supported(loads, seats):
    lo, hi = np.asarray(seats).transpose(1, 0, 2)
    for bottom, top in loads:
        overlap = np.minimum(top, hi)-np.maximum(bottom, lo)
        if not (np.isclose(bottom[1], hi[:,1]) & (overlap[:,0] > .01)
                & (overlap[:,2] > .01)).any():
            return False
    return True


def test_bracket_chain(gate):
    assert len(gate['hashira']) == 24
    assert len(gate['hijiki']) == 72
    for load, seats in [('hashira', ['lotus','board']), ('masu', ['hashira','hijiki']),
                        ('makito', ['masu']), ('hijiki', ['makito']), ('joist', ['kanawa']),
                        ('board', ['joist']), ('tie', ['ari']), ('strut', ['tie'])]:
        assert supported(gate[load], sum((gate[s] for s in seats), []))
    assert not supported(gate['hashira'], gate['lotus'][1:-1]+gate['board'])
    assert not supported(gate['masu'], gate['hashira']+gate['hijiki'][1:])
    for role in ('ari', 'kanawa'):
        for girder in gate[role]:
            assert sum(supported([girder], [seat]) for seat in gate['hijiki']) == 3


def test_three_processional_lanes(gate):
    def clear(stock):
        lo, hi = np.asarray(stock).transpose(1, 0, 2)
        for x in (-5, 0, 5):
            if ((np.minimum(hi, [x+1.4,5,8])-np.maximum(lo, [x-1.4,0,-8]))>1e-6).all(1).any():
                return False
        return True
    stock = sum(gate.values(), [])
    assert clear(stock)
    assert not clear(stock+[[[-1,0,-5],[1,3,-4]]])


@pytest.mark.parametrize('ari', [False, True])
def test_splice_section_and_lost_pin(ari):
    parts = [m for _, m in splice(14.6, 0, 0, dovetail=ari)]
    assert all(m.is_volume for m in parts)
    target = 29.2*.4*.4
    if not ari:
        assert sum(m.volume for m in parts[:2]) < target-.003
        target += .12*.1*.08  # projecting ends of transverse key
    assert sum(m.volume for m in parts) == pytest.approx(target)
