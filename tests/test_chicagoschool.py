import pytest

from core.architecture.chicagoschool import CROWNS, PRODUCT, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def checked(request, size):
    doc = author_document(request)
    doc.metadata.clear()
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('finish', VARIANTS)
@pytest.mark.parametrize('crown', CROWNS)
def test_crown_and_finish_are_independent(finish, crown):
    parts = checked(BuildRequest(product=PRODUCT, variant=finish, seed=41,
                                 parameters={'crown': crown}), (14., 23., 17.))
    details = [p for p in parts if p.role == 'crown_detail']
    assert len(details) == 22*(7 if crown == CROWNS[0] else 1)
    assert {p.material for p in details} == {
        (211, 181, 139, 255) if finish == VARIANTS[0] else (226, 212, 181, 255)}
    assert {p.substance for p in parts if p.role == 'fixed_light'} == {'window-glass'}


@pytest.mark.parametrize('crown', CROWNS)
def test_envelope_growth_and_seed(crown):
    def build(w, h, d, seed):
        return checked(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=seed,
                                    parameters={'crown': crown}), (w, h, d))
    small, large, reroll = (build(*s) for s in ((10,15,10,41), (26,36,28,41), (26,36,28,61)))
    assert sum(p.role == 'fixed_light' for p in large) > sum(p.role == 'fixed_light' for p in small)
    assert sum(p.role == 'floor' for p in large) > sum(p.role == 'floor' for p in small)
    assert [p.position for p in large if p.role == 'floor'] != [p.position for p in reroll if p.role == 'floor']
    rolled = roll_request(PRODUCT, 19)
    checked(rolled, (rolled.width, rolled.height, rolled.depth))
