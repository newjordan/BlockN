from itertools import product

import pytest

from core.architecture.casone import HIPS, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.masonry import ashlar_checks
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(hip, variant, size, seed=41):
    w, h, d = size
    return author_document(BuildRequest(product=PRODUCT, variant=variant, seed=seed,
                                        width=w, height=h, depth=d, parameters={'hip': hip}))


@pytest.mark.parametrize('variant', VARIANTS)
def test_hip_works_with_each_finish(variant):
    size = (5., 6., 9.)
    ridges = []
    for hip in HIPS:
        doc = build(hip, variant, size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size)
        r0, r1 = extent([p for p in doc.placements if p.role == 'ridge'])
        ridges.append(r1[2]-r0[2])
        assert all(c.status == 'pass' for c in historic_checks(doc) + ashlar_checks(doc))
    assert ridges[0] > ridges[1] + 1.


@pytest.mark.parametrize('hip,size', list(product(HIPS, [(4., 5., 7.), (6., 6., 8.4), (6., 7., 14.)])))
def test_envelope_edges(hip, size):
    doc = build(hip, VARIANTS[0], size)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert all(c.status == 'pass' for c in historic_checks(doc) + ashlar_checks(doc))


def test_bigger_houses_add_members_and_seed_changes_the_hip():
    small, large = [build(HIPS[0], VARIANTS[0], size) for size in ((4., 5., 7.), (6., 7., 14.))]
    for role in ('plinth', 'screen', 'rafter', 'reed'):
        assert sum(p.role == role for p in large.placements) > sum(p.role == role for p in small.placements)
    assert small.placements != build(HIPS[0], VARIANTS[0], (4., 5., 7.), seed=17).placements
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    assert author_document(request).placements == author_document(request).placements
