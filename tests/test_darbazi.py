from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.darbazi import Darbazi, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
@pytest.mark.parametrize('crown,variant', list(product(PROFILES, VARIANTS)))
def test_envelope(w, h, d, crown, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       seed=42, variant=variant, parameters={'crown': crown}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    assert not oversized(doc.placements)
    assert doc.metadata['darbazi_rules']['crown_clear_width'] == (.64 if crown == PROFILES[0] else .98)


def test_growth_and_fault_detection():
    request = replace(roll_request(PRODUCT, 19), width=5, height=4.5, depth=6)
    doc = author_document(request)
    assert doc.fingerprint() == author_document(request).fingerprint()
    assert Darbazi(request).layout() != Darbazi(replace(request, seed=42)).layout()
    assert Darbazi(replace(request, width=8, depth=9)).layout()[-1] > Darbazi(request).layout()[-1]
    rib = next(p for p in doc.placements if p.role == 'crib')
    deck = next(p for p in doc.placements if p.role == 'deck')
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {rib.id, deck.id, lintel.id}]
                      + [replace(deck, position=(0, deck.position[1], 0)),
                         replace(lintel, position=(0, 1.5, lintel.position[2]))])
    assert {key for key, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'crossed_crib_bearings', 'open_crown', 'clear_entry'}
    with pytest.raises(ValueError, match='width'):
        author_document(replace(request, width=9))
