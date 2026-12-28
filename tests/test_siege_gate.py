from core.architecture import BuildRequest, rainwright, siege_gate
from core.architecture.grammar import Bounds


def test_harrow_damage():
    request = BuildRequest(product='rainbell-keep', width=46, depth=53, seed=13,
                           parameters={'variation': 0, 'foregate': 'siege'})
    parts = rainwright.build_document(request).placements
    assert len(parts) > 10000 and siege_gate.intact(parts, 53)
    for tag in ('upper_ring', 'lower_ring', 'beak', 'slot_bridge', 'ascent', 'lunette'):
        lost = next(p for p in parts if tag in p.parameters and
                    (not tag.endswith('_ring') or p.parameters.get('keystone')))
        assert not siege_gate.intact([p for p in parts if p is not lost], 53)
    for x, y, z in ((0, 1, 8), (0, 4, 4.2), (0, 5, 7.2), (.75, 4, -1.25),
                    (-5, 1, 9.5), (5, 1, 2), (2.5, 6, 2.8), (-9, 5, 5), (9, 2, 11)):
        plug = Bounds((x, y, z-40.5), (x+.08, y+.08, z-40.42))
        assert not siege_gate.clear([plug], 53)
