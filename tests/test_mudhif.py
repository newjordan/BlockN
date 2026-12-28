from collections import Counter
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.mudhif import DOOR, FLOOR, HEAD, PRODUCT, PROFILES, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(profile, finish, size=(7., 5.5, 16.)):
    w,h,d = size
    return author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish, width=w,
                                        height=h, depth=d, parameters={'arch-profile': profile}))


@pytest.mark.parametrize('profile,finish', list(product(PROFILES, VARIANTS)))
def test_independent_shape_and_finish(profile, finish):
    doc = build(profile, finish)
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    leg = next(p for p in doc.placements if p.role == 'bundle' and p.parameters['segment'] == 0)
    assert leg.position[1]+leg.dimensions[1]/2 == pytest.approx((.26 if profile == PROFILES[0] else .33)*5.5)
    assert leg.material[:3] == ((199, 156, 88) if finish == VARIANTS[0] else (159, 146, 117))


def test_size_growth_and_fixed_portal():
    counts = []
    for size in ((5., 4.2, 10.), (10., 8., 28.)):
        doc = build(PROFILES[1], VARIANTS[1], size)
        lo,hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size, abs=2e-6)
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
        front = [p for p in doc.placements if p.role == 'screen' and p.position[2] < 0]
        below = [p for p in front if p.position[1] < FLOOR+HEAD]
        assert min(abs(p.position[0])-p.dimensions[0]/2 for p in below) == pytest.approx(DOOR/2)
        above = [p for p in front if abs(p.position[0])-p.dimensions[0]/2 < DOOR/4]
        assert min(p.position[1]-p.dimensions[1]/2 for p in above) == pytest.approx(FLOOR+HEAD)
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[1][r] > counts[0][r] for r in counts[0])


def test_roll_reproducibility_and_missing_arch_piece():
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    doc = author_document(request)
    assert doc.placements == author_document(request).placements
    doc.placements.remove(next(p for p in doc.placements if p.role == 'bundle'))
    assert next(c for c in historic_checks(doc) if c.code == 'mudhif.complete_frames').status != 'pass'


def test_purlin_joints_follow_geometry_not_course_tags():
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, width=5., height=4.2, depth=10.))
    ties = [p for p in doc.placements if p.role == 'purlin']
    run = sorted((p for p in ties if p.position[:2] == ties[0].position[:2]), key=lambda p: p.position[2])
    member = run[2]
    x, y, z = member.position

    def check():
        return next(c for c in historic_checks(doc) if c.code == 'mudhif.continuous_purlins')

    # Slip one tie without changing labels, length, overall span or count.
    # The second end overlaps its neighbour by exactly the amount missing here.
    member.position = x, y, z + .04
    result = check()
    assert result.status == 'fail' and member.id in result.primitive_ids
    member.position = x, y, z

    doc.placements.reverse()
    for p in ties:
        del p.parameters['course']
    assert check().status == 'pass'
    member.position = x + .18, y, z
    assert member.id in check().primitive_ids
    doc.placements.remove(member)
    assert check().status == 'fail'
    for p in run:
        if p is not member:
            doc.placements.remove(p)
    assert check().status == 'fail'  # a whole absent run has no internal gap
