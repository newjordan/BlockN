from itertools import product

import pytest

from core.architecture.cycladicmill import HEAD, PRODUCT, ROTORS, VARIANTS, CycladicMill, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def mill(rotor=ROTORS[0], finish=VARIANTS[0], seed=41, **size):
    return author_document(BuildRequest(product=PRODUCT, parameters={'rotor': rotor},
                                        variant=finish, seed=seed, **size))


@pytest.mark.parametrize('rotor,finish', list(product(ROTORS, VARIANTS)))
def test_rotor_and_finish_are_independent(rotor, finish):
    doc = mill(rotor, finish)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((10, 11, 6))
    sails = [p for p in doc.placements if p.role == 'cloth']
    assert len(sails) == (8 if rotor == ROTORS[0] else 12)
    assert sails[0].material[:3] == ((225, 226, 215) if finish == VARIANTS[0] else (222, 178, 105))
    assert all(c.status == 'pass' for c in historic_checks(doc))


def test_scaling_and_clearance():
    small = mill(width=8, height=9, depth=5)
    large = mill(width=12, height=14, depth=7)
    for doc, size in ((small, (8, 9, 5)), (large, (12, 14, 7))):
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        assert all(c.status == 'pass' for c in historic_checks(doc))
        bottom = min(p.position[1]-p.dimensions[1]/2 for p in doc.placements if p.role == 'spar')
        assert bottom == pytest.approx(size[1]-size[0])
        lintel = next(p for p in doc.placements if p.role == 'lintel')
        assert lintel.position[1]-lintel.dimensions[1]/2 == pytest.approx(HEAD)
        vertices = lintel.parameters['vertices']
        assert min(abs(z*lintel.dimensions[2]) for _, _, z in vertices if abs(z) > 1e-8) == pytest.approx(.52)
    for role in ('drum', 'thatch', 'rafter'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    with pytest.raises(ValueError, match='height/width'):
        mill(width=12, height=9)


def test_seeded_requests_and_missing_sail_detection():
    request = roll_request(PRODUCT, 19)
    assert request == roll_request(PRODUCT, 19)
    rolled = author_document(request)
    assert all(c.status == 'pass' for c in historic_checks(rolled))
    doc = mill(seed=19)
    assert doc.placements == mill(seed=19).placements
    assert CycladicMill(doc.request).layout() != CycladicMill(mill(seed=20).request).layout()
    doc.placements.remove(next(p for p in doc.placements if p.role == 'cloth'))
    assert not next(c for c in rule_checks(doc, None) if c[0] == 'cloth_rhythm')[1]
