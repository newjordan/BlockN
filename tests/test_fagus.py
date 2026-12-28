from collections import Counter
from itertools import product

import pytest

from core.architecture.fagus import LIGHTS, PRODUCT, VARIANTS, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def factory(lights=LIGHTS[0], variant=VARIANTS[0], seed=41, size=(13., 11., 22.)):
    w, h, d = size
    return author_document(BuildRequest(product=PRODUCT, seed=seed, variant=variant,
                                        width=w, height=h, depth=d, parameters={'lights': lights}))


@pytest.mark.parametrize('lights,variant', list(product(LIGHTS, VARIANTS)))
def test_glazing_and_finish_are_independent(lights, variant):
    doc = factory(lights, variant)
    assert all(check.status == 'pass' for check in historic_checks(doc))
    panes = [p for p in doc.placements if p.role == 'pane']
    assert max(p.parameters['row'] for p in panes) == (1 if lights == LIGHTS[0] else 2)
    assert next(p.material for p in doc.placements if p.role == 'brick') == (
        (191, 158, 106, 255) if variant == VARIANTS[0] else (151, 78, 58, 255))


def test_scaling_keeps_entry_fixed_and_adds_members():
    counts = []
    for size in ((9., 7.5, 12.), (24., 19., 42.)):
        doc = factory(size=size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        assert all(check.status == 'pass' for check in historic_checks(doc))
        doors = [p for p in doc.placements if p.role == 'door']
        assert len(doors) == 2
        assert all(p.dimensions[:2] == pytest.approx((.82, 2.36)) for p in doors)
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][r] > counts[0][r] for r in ('pane', 'column', 'joist', 'brick'))
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)
    assert factory(seed=5).placements == factory(seed=5).placements


def test_missing_corner_lights_and_column_detected():
    doc = factory()
    doc.placements.remove(next(p for p in doc.placements if p.role == 'column'))
    doc.placements[:] = [p for p in doc.placements if not (
        p.role == 'pane' and p.parameters['side'] == 'front' and p.parameters['bay'] == 0)]
    checks = {code: ok for code, ok, *_ in rule_checks(doc, None)}
    assert not checks['corner_lights']
    assert not checks['column_grid']
