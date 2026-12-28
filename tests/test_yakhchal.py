from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.service import author_document
from core.architecture.yakhchal import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
@pytest.mark.parametrize('profile', PROFILES)
def test_dome_limits(width, height, depth, profile):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           seed=54, parameters={'dome-profile': profile})
    doc = author_document(request)
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2, 0, -depth/2))
    assert high == pytest.approx((width/2, height, depth/2))
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    treads = [p for p in doc.placements if p.role == 'stair']
    assert len(treads) == 6
    assert [p.dimensions[0] for p in treads] == pytest.approx([.92]*6)


def test_wider_wall_adds_piers_and_profile_is_independent_of_finish():
    request = BuildRequest(product=PRODUCT, width=10, seed=54,
                           variant=VARIANTS[1], parameters={'dome-profile': PROFILES[0]})
    narrow = author_document(request)
    wide = author_document(replace(request, width=20))
    assert narrow.fingerprint() == author_document(narrow.request).fingerprint()
    def pier_indices(doc):
        return {p.parameters['pier_index'] for p in doc.placements if p.role == 'pier'}
    assert len(pier_indices(wide)) > len(pier_indices(narrow))
    broken = replace(wide, placements=[p for p in wide.placements if p.role != 'crown'])
    assert not next(rule_checks(broken, None))[1]
