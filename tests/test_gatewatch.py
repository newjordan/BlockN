from core.architecture import BuildRequest, castle, castleworks as stone


def test_gatewatch_damage():
    parts = castle.build_document(BuildRequest(product='norman-castle', variant='square-towers',
                                               seed=13, parameters={'variation': 0})).placements
    assert len(parts) > 10000 and stone.crown_intact(parts)
    for tag in ('console', 'chute', 'watch_ring'):
        lost = next(p for p in parts if p.parameters.get(tag) == 3 and
                    (tag != 'watch_ring' or p.parameters['keystone']))
        broken = [p for p in parts if p is not lost]
        assert not stone.crown_intact(broken)
        if tag == 'watch_ring':
            assert not stone._closed([p for p in broken if p.parameters.get(tag) == 3])
    boxes = list(map(stone.Bounds.of, parts))
    assert stone.chutes_clear(boxes, -29.3, 12.44)
    boxes.append(stone.Bounds((.2, 8, -30), (.8, 9, -29.5)))
    assert not stone.chutes_clear(boxes, -29.3, 12.44)
