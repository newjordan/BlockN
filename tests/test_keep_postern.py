import pytest
from core.architecture.service import author_document
from scripts.postern_plates import Bounds, inspect


def test_rear_postern():
    parts = author_document(dict(product='norman-castle', variant='drum-towers', detail='concept',
                                 seed=13, parameters={'variation': 0})).placements
    boxes = {p.id: Bounds.of(p) for p in parts}
    inspect(boxes)
    for key, failure in [('castle.bridge.0002', 'missing timber'),
                         (next(k for k, b in boxes.items() if '.gallery_pier.' in k and b.high[2] > 21
                               and b.high[1] > 7.8 and b.low[2] < 21.35), 'lost bearing')]:
        with pytest.raises(AssertionError, match=failure):
            inspect({k: b for k, b in boxes.items() if k != key})
    boxes['plug'] = Bounds((-2.5, 8.6, 19), (-1.5, 10, 20))
    with pytest.raises(AssertionError, match='blocked crossing'):
        inspect(boxes)
