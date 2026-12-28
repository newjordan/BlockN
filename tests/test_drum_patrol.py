from copy import deepcopy
from core.architecture import BuildRequest, castleworks
from core.architecture.castle import Castle


def test_patrol_damage():
    c = Castle(BuildRequest(product='norman-castle', variant='drum-towers', detail='concept',
                            parameters={'variation': 0}))
    c.compose()
    parts = c.placements

    def passes(row):
        return next(ok for name, ok, *_ in castleworks.checks(row) if name == 'drum_patrol')

    assert passes(parts)
    for role in ('drum_step', 'drum_balk', 'drum_flag', 'drum_bed', 'drum_lintel'):
        p = next(p for p in parts if p.role == role)
        assert not passes([q for q in parts if q is not p])
        shifted = deepcopy(p)
        shifted.position = p.position[0], p.position[1]+.4, p.position[2]
        assert not passes([shifted if q is p else q for q in parts])
