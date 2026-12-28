from itertools import product

import pytest

from core.architecture.chhatri import PROFILES, PRODUCT, STAIR, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def pavilion(profile=PROFILES[0], finish=VARIANTS[0], seed=41, **size):
    return author_document(BuildRequest(product=PRODUCT, seed=seed, variant=finish,
                                       parameters={'dome-profile': profile}, **size))


@pytest.mark.parametrize('profile,finish', list(product(PROFILES, VARIANTS)))
def test_profiles_and_materials(profile, finish):
    doc = pavilion(profile, finish)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx((7, 8, 7))
    assert not [c for c in historic_checks(doc) if c.status != 'pass']
    assert {p.substance for p in doc.placements} == {'sandstone' if finish == VARIANTS[0] else 'marble'}
    assert {p.dimensions[0] for p in doc.placements if p.role == 'step'} == {STAIR}
    dome = [p for p in doc.placements if p.role == 'voussoir']
    outer_radius = max(p.position[0]+p.dimensions[0]/2 for p in dome)
    drum_radius = max(p.position[0]+p.dimensions[0]/2 for p in doc.placements if p.role == 'drum')
    assert (outer_radius > drum_radius+.1) == (profile == PROFILES[0])
    # Each sector stays to one side of the axis: no masonry disk fills the dome.
    assert all(any(abs(p.position[i]) > p.dimensions[i]/2 for i in (0, 2)) for p in dome)


def test_size_and_seed_change_the_build():
    counts = []
    for width, height, depth in ((5, 6, 5.8), (10, 11, 8.6)):
        doc = pavilion(seed=92, width=width, height=height, depth=depth)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx((width, height, depth))
        assert not [c for c in historic_checks(doc) if c.status != 'pass']
        assert {p.dimensions[0] for p in doc.placements if p.role == 'step'} == {STAIR}
        counts.append(sum(p.role == 'voussoir' for p in doc.placements))
    assert counts[1] > counts[0]
    assert roll_request(PRODUCT, 92) == roll_request(PRODUCT, 92)
    first = pavilion(seed=92)
    assert first.placements == pavilion(seed=92).placements
    assert next(p.position for p in first.placements if p.role == 'lintel') != next(
        p.position for p in pavilion(seed=93).placements if p.role == 'lintel')
