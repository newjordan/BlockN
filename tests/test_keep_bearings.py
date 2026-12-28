import pytest
from scripts.newel_plates import REQUEST, author_document, inspect, np


def test_newel_bearings():
    members = author_document(REQUEST).placements
    boxes = {p.id: np.array(p.position) + np.array([[-.5], [.5]]) * p.dimensions for p in members}
    beams = [p.id for p in members if p.role == 'newel_bearer']
    assert inspect(boxes, members) == len(beams)
    missing = boxes.pop(beams[1])
    with pytest.raises(AssertionError, match='broken row'):
        inspect(boxes, members)
    boxes[beams[1]] = missing - [0, .4, 0]
    with pytest.raises(AssertionError, match='unseated shaft'):
        inspect(boxes, members)
