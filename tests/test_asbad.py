import pytest

from core.architecture.asbad import PRODUCT, ROTORS, VARIANTS
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(size, rotor=ROTORS[0], variant=VARIANTS[0], seed=41):
    w, h, d = size
    doc = author_document(BuildRequest(product=PRODUCT, variant=variant, seed=seed,
                                       width=w, height=h, depth=d, parameters={'rotor': rotor}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc.placements


@pytest.mark.parametrize('rotor,count', tuple(zip(ROTORS, (6, 8))))
@pytest.mark.parametrize('variant', VARIANTS)
def test_rotors_and_finishes(rotor, count, variant):
    parts = build((8, 7, 6), rotor, variant)
    for room in (0, 1):
        blades = [p for p in parts if p.role == 'reed' and p.parameters['room'] == room]
        assert {p.parameters['paddle'] for p in blades} == set(range(count))
        assert all(p.substance == 'reed-bundle' for p in blades)


def test_envelope_module_growth_and_roll():
    # Just beyond the first bay-count transition produces the narrowest rooms.
    small = build((4.681, 6, 4.8))
    large = build((17, 9, 8))
    for role in ('shaft', 'adobe', 'joist', 'deck', 'reed'):
        assert sum(p.role == role for p in large) > sum(p.role == role for p in small)
    request = roll_request(PRODUCT, 41)
    assert request == roll_request(PRODUCT, 41)
    assert author_document(request).placements == author_document(request).placements
    a = next(p.position for p in small if p.role == 'reed')
    b = next(p.position for p in build((4.681, 6, 4.8), seed=17) if p.role == 'reed')
    assert a != b
