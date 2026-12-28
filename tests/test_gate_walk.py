from copy import deepcopy
import pytest
from core.architecture import BuildRequest, castleworks
from core.architecture.castle import Castle


@pytest.mark.parametrize('seed', [1, 13])
def test_gate_crossing(seed):
    c = Castle(BuildRequest(product='norman-castle', detail='concept', seed=seed, variant='square-towers'))
    c.compose()

    def passes(row):
        return next(ok for name, ok, *_ in castleworks.checks(row) if name == 'gate_walk')

    assert passes(c.placements)
    x, front, width, depth, y = next(p.parameters['gate_walk'] for p in c.placements if 'gate_walk' in p.parameters)
    for role in ('corbel', 'chamber_ledger', 'chamber_board'):
        p = next(p for p in c.placements if p.role == role and (role != 'corbel' or 'gate_walk' in p.parameters))
        assert not passes([q for q in c.placements if q is not p])
        shifted = deepcopy(p)
        shifted.position = p.position[0], p.position[1]+.4, p.position[2]
        assert not passes([shifted if q is p else q for q in c.placements])
    c.member('gate_tower', x-3, x-2.8, y, y+2, front+2.3, front+3.6)
    assert not passes(c.placements)
