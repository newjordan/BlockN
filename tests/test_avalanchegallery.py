from itertools import product

import pytest

from core.architecture.avalanchegallery import PRODUCT, SUPPORTS, VARIANTS, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def gallery(supports=SUPPORTS[0], finish=VARIANTS[0], seed=41, **size):
    return author_document(BuildRequest(product=PRODUCT, parameters={'supports': supports},
                                        variant=finish, seed=seed, **size))


@pytest.mark.parametrize('supports,finish', list(product(SUPPORTS, VARIANTS)))
def test_gallery_styles(supports, finish):
    doc = gallery(supports, finish)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((9, 6.5, 24))
    assert all(c.status == 'pass' for c in historic_checks(doc))
    pier = next(p for p in doc.placements if p.role == 'pier')
    assert pier.material[:3] == ((162, 167, 164) if finish == VARIANTS[0] else (180, 156, 126))
    assert pier.dimensions[0] == pytest.approx(.46 if supports == SUPPORTS[0] else .80)
    slab = next(p for p in doc.placements if p.role == 'roof_slab')
    vertices = slab.parameters['vertices']
    assert max(y for x, y, _ in vertices if x > .49) > max(y for x, y, _ in vertices if x < -.49)


def test_scaling_and_seed():
    small = gallery(SUPPORTS[1], width=8, height=5.8, depth=12)
    large = gallery(SUPPORTS[1], width=13, height=8, depth=64)
    for doc, size in ((small, (8, 5.8, 12)), (large, (13, 8, 64))):
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        assert all(c.status == 'pass' for c in historic_checks(doc))
    for role in ('pier', 'roof_slab', 'guard', 'retaining_wall'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    assert roll_request(PRODUCT, 19) == roll_request(PRODUCT, 19)
    assert gallery(seed=19).placements == gallery(seed=19).placements
    assert gallery(seed=19).placements != gallery(seed=20).placements


def test_clearance_gate_detects_intrusion():
    doc = gallery()
    pier = next(p for p in doc.placements if p.role == 'pier')
    pier.position = (0., *pier.position[1:])
    check = next(row for row in rule_checks(doc, None) if row[0] == 'clear_carriageway')
    assert not check[1] and pier.id in check[-1]
