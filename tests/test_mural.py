from core.architecture import BuildRequest, mural, rainwright
from core.architecture.grammar import Bounds


def test_north_range_damage():
    doc = rainwright.build_document(BuildRequest(product='rainbell-keep', variant='kingfisher',
                                                  width=46, depth=53, seed=13, parameters={'variation': 0}))
    parts = doc.placements
    assert len(parts) > 10000 and mural.intact(parts, 26)
    for tag in ('header', 'lintel', 'seat', 'hood', 'splay'):
        lost = next(p for p in parts if tag in p.parameters)
        assert not mural.intact([p for p in parts if p is not lost], 26)
    for x, y, z in ((4, 6, 24.3), (9, .9, 25), (2, 2, 25), (0, 1, 19)):
        plug = Bounds((x, y, z), (x+.1, y+.1, z+.1))
        assert not mural.clear([plug], 26)
