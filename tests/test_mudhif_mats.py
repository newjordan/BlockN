import pytest

from core.architecture import BuildRequest
from core.architecture.historic import historic_checks
from core.architecture.mudhif import PRODUCT
from core.architecture.prisms import side_contact
from core.architecture.service import author_document


def test_oblique_side_contact_not_envelope_overlap():
    bed = [(0., 0.), (1., 0.), (0., 1.)]
    for delta, depth, area in ((.02, 0., 0.), (0., 0., .25), (-.02, .02, 0.)):
        shift = delta / 2**.5
        panel = [(x+shift, y+shift) for x, y in ((.25, .75), (.75, .25), (1., 1.))]
        assert side_contact(bed, panel, .5/2**.5) == pytest.approx((depth, area))
        assert side_contact(panel, bed, 0.) == (0., 0.)
    tip = [(1., 0.), (2., 0.), (1., 1.)]
    assert side_contact(bed, tip, 1.) == (0., 0.)


def test_peaked_crown_clearance_and_local_mat_damage():
    # The peak falls directly over a square tie, not between ties.
    req = BuildRequest(product=PRODUCT, seed=88, width=5.6, height=5.6, depth=12.,
                       parameters={'arch-profile': 'peaked-arch'})
    doc = author_document(req)
    mat = next(p for p in doc.placements if p.role == 'mat' and p.parameters['course'] == 16)
    for p in doc.placements:
        p.parameters.pop('course', None)

    def check():
        return next(c for c in historic_checks(doc) if c.code == 'mudhif.mat_seats')

    assert check().status == 'pass'
    x, y, z = mat.position
    for dy in (-.01, .01):
        mat.position = x, y+dy, z
        assert check().primitive_ids == [mat.id]
    doc.placements.remove(mat)
    assert check().status == 'fail'
