from collections import Counter
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.mayahouse import ENTRY, HEAD, PRODUCT, PROFILES, VARIANTS, rule_checks
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(profile, finish, size):
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'roof-profile': profile}))


@pytest.mark.parametrize('profile,finish', list(product(PROFILES, VARIANTS)))
def test_oval_plan_and_envelope(profile, finish):
    counts = []
    for size in ((4.8, 4.6, 8.), (6.8, 6.5, 14.)):
        doc = build(profile, finish, size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size, abs=1e-6)
        assert all(c.status == 'pass' for c in historic_checks(doc))
        assert next(p.material for p in doc.placements if p.role == 'render') == (
            (230, 218, 190, 255) if finish == VARIANTS[0] else (192, 137, 81, 255))
        lintel = next(p for p in doc.placements if p.role == 'lintel')
        assert lintel.dimensions[2] == pytest.approx(ENTRY)
        assert lintel.position[1]-lintel.dimensions[1]/2 == pytest.approx(.18+HEAD)
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][r] > counts[0][r] for r in ('footing', 'pole', 'palm', 'rafter'))


def test_seed_profile_and_missing_hip():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    doc = author_document(request)
    assert doc.placements == author_document(request).placements
    flat, swept = (build(p, VARIANTS[0], (5.8, 5.4, 10.2)) for p in PROFILES)
    def first_course(document):
        return next(p.position[1] for p in document.placements if p.role == 'palm')
    assert first_course(flat) > first_course(swept)
    doc.placements[:] = [p for p in doc.placements if not (
        p.role == 'palm' and p.parameters.get('zone') == 'south-hip')]
    assert not next(c[1] for c in rule_checks(doc, None) if c[0] == 'palm_hip_coverage')
