from collections import Counter
from itertools import product

import pytest

from core.architecture.aframe import GABLES, PRODUCT, VARIANTS, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def cabin(gable=GABLES[0], variant=VARIANTS[0], seed=41, **size):
    return author_document(BuildRequest(product=PRODUCT, parameters={'gable': gable},
                                        variant=variant, seed=seed, **size))


@pytest.mark.parametrize('gable,variant', list(product(GABLES, VARIANTS)))
def test_gable_and_finish_are_independent(gable, variant):
    doc = cabin(gable, variant)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((8., 7., 11.))
    failures = [check for check in historic_checks(doc) if check.status != 'pass']
    assert not failures, failures
    assert any(abs(p.position[0]) > .52 for p in doc.placements if p.role == 'glass') == (gable == GABLES[0])
    assert next(p for p in doc.placements if p.role == 'roof_pan').material == (
        (59, 112, 104, 255) if variant == VARIANTS[0] else (102, 65, 50, 255))


def test_size_seed_and_human_scale_entry():
    counts = []
    for w, h, d in ((6., 5.5, 6.), (11., 10., 20.)):
        doc = cabin(width=w, height=h, depth=d)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((w, h, d))
        failures = [check for check in historic_checks(doc) if check.status != 'pass']
        assert not failures, failures
        leaf = next(p for p in doc.placements if p.role == 'door')
        assert leaf.dimensions[:2] == pytest.approx((.96, 2.064))
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][role] > counts[0][role] for role in ('roof_pan', 'rafter', 'floorboard'))
    assert cabin(seed=1).placements == cabin(seed=1).placements
    assert cabin(seed=1).placements != cabin(seed=2).placements
    assert roll_request(PRODUCT, 41) == roll_request(PRODUCT, 41)


def test_rules_detect_blocked_opening_and_missing_pan():
    doc = cabin()
    doc.placements.remove(next(p for p in doc.placements if p.role == 'roof_pan'))
    block = next(p for p in doc.placements if p.role == 'siding')
    block.position = (0., 1.5, -5.4)
    checks = {row[0]: row for row in rule_checks(doc, None)}
    assert not checks['roof_pan_layout'][1]
    assert not checks['clear_entry'][1] and block.id in checks['clear_entry'][-1]
