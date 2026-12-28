from collections import Counter
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.rong import DOOR, FLOOR, HEAD, PRODUCT, RIDGES, VARIANTS, rule_checks
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(ridge=RIDGES[0], variant=VARIANTS[0], size=(8., 13., 15.)):
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=variant,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'ridge-profile': ridge}))


@pytest.mark.parametrize('ridge,variant', list(product(RIDGES, VARIANTS)))
def test_independent_ridge_and_finish(ridge, variant):
    doc = build(ridge, variant)
    assert all(c.status == 'pass' for c in historic_checks(doc))
    caps = [p for p in doc.placements if p.role == 'ridge']
    assert caps[0].material == ((168, 128, 67, 255) if variant == VARIANTS[0]
                                else (155, 147, 116, 255))
    tops = [p.position[1]+p.dimensions[1]/2 for p in caps]
    assert max(tops)-min(tops) == pytest.approx(.64 if ridge == RIDGES[1] else 0.)


def test_envelope_scaling_and_open_portal():
    counts = []
    for size in ((6., 9., 10.), (12., 19., 25.)):
        doc = build(RIDGES[1], size=size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        assert all(c.status == 'pass' for c in historic_checks(doc))
        treads = [p for p in doc.placements if p.role == 'stair']
        assert len(treads) == 8
        assert treads[-1].dimensions[0] == pytest.approx(DOOR)
        assert treads[-1].position[1]+treads[-1].dimensions[1]/2 == pytest.approx(FLOOR)
        front = [p for p in doc.placements if p.role == 'screen' and p.parameters.get('end') == -1]
        assert min(p.position[1]-p.dimensions[1]/2 for p in front
                   if abs(p.position[0]) < DOOR/2) == pytest.approx(HEAD)
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][role] > counts[0][role] for role in ('post','rafter','thatch','deck'))
    request = roll_request(PRODUCT, 113)
    assert request == roll_request(PRODUCT, 113)
    assert author_document(request).placements == author_document(request).placements


def test_rules_detect_missing_structure_and_screen():
    doc = build()
    doc.placements.remove(next(p for p in doc.placements if p.role == 'rafter'))
    doc.placements[:] = [p for p in doc.placements if p.parameters.get('end') != -1]
    checks = {code: passed for code, passed, *_ in rule_checks(doc, None)}
    assert checks == {'paired_frames': False, 'front_portal': False}
