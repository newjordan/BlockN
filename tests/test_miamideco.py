import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.miamideco import EYEBROWS, PRODUCT, VARIANTS
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def checked(request, size):
    doc = author_document(request)
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('finish', VARIANTS)
@pytest.mark.parametrize('shade', EYEBROWS)
def test_finish_and_shade_are_independent(finish, shade):
    parts = checked(BuildRequest(product=PRODUCT, variant=finish, seed=41,
                                 parameters={'eyebrows': shade}), (15., 11., 13.))
    assert sum(p.role == 'eyebrow' for p in parts) == (6 if shade == EYEBROWS[0] else 18)
    assert all(p.substance == 'window-glass' for p in parts if p.role == 'sash')
    assert {p.material for p in parts if p.role == 'eyebrow'} == {
        (52, 127, 122, 255) if finish == VARIANTS[0] else (186, 80, 64, 255)}


def test_growth_and_seed():
    def build(w, h, d, seed):
        return checked(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=seed,
                                    parameters={'eyebrows': EYEBROWS[1]}), (w,h,d))
    small, large, reroll = (build(*size) for size in ((10,8,9,41),(24,19,22,41),(24,19,22,61)))
    assert sum(p.role == 'sash' for p in large) > sum(p.role == 'sash' for p in small)
    assert [p.position for p in large if p.role == 'deck'] != [p.position for p in reroll if p.role == 'deck']
    rolled = roll_request(PRODUCT, 19)
    checked(rolled, (rolled.width, rolled.height, rolled.depth))
