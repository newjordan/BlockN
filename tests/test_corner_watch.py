from copy import deepcopy
import pytest
from core.architecture import BuildRequest, castleworks
from core.architecture.castle import Castle


@pytest.mark.parametrize('sign', (-1, 1))
def test_watch_damage(sign):
    c = Castle(BuildRequest(product='norman-castle', detail='concept'))
    c.compose()
    parts = c.placements

    def passes(row):
        return next(ok for name, ok, *_ in castleworks.checks(row) if name == 'corner_watch')

    assert passes(parts)
    for role in ('watch_lintel', 'floor_joist', 'floor_boards', 'tower_deck'):
        p = next(p for p in parts if p.role == role and 'watch' in p.parameters and sign*p.position[0] > 0)
        assert not passes([q for q in parts if q is not p])
        shifted = deepcopy(p)
        shifted.position = p.position[0], p.position[1]+.4, p.position[2]
        assert not passes([shifted if q is p else q for q in parts])
    x, z, h, walk, _ = p.parameters['watch']
    c.member('mural_tower', x-2, x+2, walk, walk+2, z-h, z-h+.4)
    assert not passes(parts)
