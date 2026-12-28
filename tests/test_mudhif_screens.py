from core.architecture import BuildRequest
from core.architecture.historic import historic_checks
from core.architecture.mudhif import PRODUCT
from core.architecture.prisms import closed_sides
from core.architecture.service import author_document


def test_split_joints_must_close_through_the_full_thickness():
    def box(x, y, w=1., h=1.):
        return [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]

    tile = box(0, 0)
    around = [(box(x, y), .13) for x, y in [(-1, 0), (1, 0), (0, -1)]]
    around.append((box(0, 1, .4), .13))
    end = box(.4, 1, .6)
    assert closed_sides(tile, .13, [*around, (end, .13)])
    assert not closed_sides(tile, .13, [*around, (end, .12)])
    assert not closed_sides(tile, .13, [*around, (box(.4, .99, .6), .13)])


def test_missing_field_panel_leaves_open_seams_even_with_both_frames_complete():
    req = BuildRequest(product=PRODUCT, seed=239, width=6.45, height=4.2, depth=11.,
                       parameters={'arch-profile': 'peaked-arch'})
    doc = author_document(req)
    screens = [p for p in doc.placements if p.role == 'screen']
    for p in screens:
        del p.parameters['face']
    doc.placements.reverse()

    def audit():
        return next(c for c in historic_checks(doc) if c.code == 'mudhif.screen_fit')

    assert audit().status == 'pass'
    field = min((p for p in screens if p.position[2] > 0),
                key=lambda p: abs(p.position[0])+abs(p.position[1]-1.2))
    doc.placements.remove(field)
    broken = audit()
    assert broken.status == 'fail'
    assert len(broken.primitive_ids) == 4
    assert all(p.position[2] > 0 for p in screens if p.id in broken.primitive_ids)
