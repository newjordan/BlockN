from collections import Counter
from itertools import product

import pytest

from core.architecture.giyofu import ClockSchool, ENTRY, HEAD, PRODUCT, PROFILES, VARIANTS, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(profile, finish, size=(15., 11., 10.)):
    w, h, d = size
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                        width=w, height=h, depth=d, parameters={'tower-cap': profile}))


@pytest.mark.parametrize('profile,finish', list(product(PROFILES, VARIANTS)))
def test_profile_and_finish(profile, finish):
    doc = build(profile, finish)
    assert {p.parameters['cap_stage'] for p in doc.placements if 'cap_stage' in p.parameters} == (
        {0} if profile == PROFILES[0] else {0, 1})
    assert next(p for p in doc.placements if p.role == 'board').material == (
        (232, 223, 198, 255) if finish == VARIANTS[0] else (213, 175, 111, 255))
    assert all(c.status == 'pass' for c in historic_checks(doc))


def test_member_counts_grow_without_stretching_entrance():
    counts = []
    for size in ((10.,10.,8.), (24.,15.,15.)):
        doc = build(PROFILES[1], VARIANTS[0], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size, abs=2e-6)
        _, front, _, _, _ = ClockSchool(doc.request).layout()
        for x in (-ENTRY/2+.01, 0., ENTRY/2-.01):
            point = (x, .28+HEAD-.01, front+.06)
            assert not any(all(abs(v-c) < d/2-1e-6 for v,c,d in zip(point,p.position,p.dimensions))
                           for p in doc.placements)
        assert all(c.status == 'pass' for c in historic_checks(doc))
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][role] > counts[0][role] for role in ('board','tile','rafter','glass'))


def test_seed_and_incomplete_clock():
    request = roll_request(PRODUCT, 28)
    assert request == roll_request(PRODUCT, 28)
    doc = author_document(request)
    assert doc.placements == author_document(request).placements
    assert next(c for c in rule_checks(doc, None) if c[0] == 'clock_assembly')[1]
    doc.placements.remove(next(p for p in doc.placements if 'hand' in p.parameters))
    assert not next(c for c in rule_checks(doc, None) if c[0] == 'clock_assembly')[1]
