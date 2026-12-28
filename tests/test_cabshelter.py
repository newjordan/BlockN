import pytest

from core.architecture.cabshelter import DOOR, FLOOR, HEAD, PRODUCT, ROOFS, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(roof, variant, size, seed=41):
    w, h, d = size
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       variant=variant, seed=seed, parameters={'roof': roof}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [check.code for check in historic_checks(doc) if check.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('roof', ROOFS)
@pytest.mark.parametrize('variant', VARIANTS)
def test_roof_and_finish(roof, variant):
    parts = build(roof, variant, (2.8, 3.45, 5.8))
    assert any(p.role == 'slate' and p.parameters['roof_face'] == 'end' for p in parts) == (roof == 'hipped')
    assert any(p.parameters.get('face') == 'gable' for p in parts) == (roof == 'gabled')
    door = next(p for p in parts if p.role == 'rail' and p.parameters.get('face') == 'front'
                and abs(p.position[0]) < 1e-7)
    assert door.dimensions[0] == pytest.approx(DOOR)
    assert door.position[1]-door.dimensions[1]/2 == pytest.approx(FLOOR+HEAD)


def test_module_growth_and_seed():
    small = build('hipped', VARIANTS[0], (2.5, 3.25, 4.4))
    large = build('hipped', VARIANTS[0], (3.3, 4.1, 8.4))
    for role in ('glass', 'post', 'bench', 'slate'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    assert author_document(request).placements == author_document(request).placements
    assert small != build('hipped', VARIANTS[0], (2.5, 3.25, 4.4), seed=17)


@pytest.mark.parametrize('roof', ROOFS)
def test_widest_lowest_roof(roof):
    build(roof, VARIANTS[0], (3.3, 3.25, 4.4))
