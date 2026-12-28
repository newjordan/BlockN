from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document
from core.architecture.toda import PRODUCT, PROFILES, SIZE, VARIANTS, Toda, rule_checks


@pytest.mark.parametrize('vault,variant', list(product(PROFILES, VARIANTS)))
@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope_and_craft(vault, variant, width, height, depth):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           seed=42, variant=variant, parameters={'vault': vault})
    doc = author_document(request)
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2, 0, -depth/2))
    assert high == pytest.approx((width/2, height, depth/2))
    assert not oversized(doc.placements)
    assert all(check[1] for check in rule_checks(doc, None))
    assert doc.metadata['toda_rules']['vault'] == vault


def test_seed_growth_and_fault_detection():
    request = BuildRequest(product=PRODUCT, seed=42, parameters={'vault': PROFILES[0]})
    doc = author_document(request)
    assert author_document(request).fingerprint() == doc.fingerprint()
    assert Toda(request).layout() != Toda(replace(request, seed=3)).layout()
    assert Toda(request).layout()[3] > Toda(replace(request, parameters={'vault': PROFILES[1]})).layout()[3]
    assert len(Toda(replace(request, depth=8.4)).layout()[-1]) > len(Toda(request).layout()[-1])
    assert all(check[1] for check in rule_checks(author_document(roll_request(PRODUCT, 19)), None))
    rib = next(p for p in doc.placements if p.role == 'rib')
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    moved = replace(lintel, position=(0, .55, lintel.position[2]))
    damaged = replace(doc, placements=[moved if p.id == lintel.id else p
                                       for p in doc.placements if p.id != rib.id])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {'rib_frames', 'clear_entry'}
    with pytest.raises(ValueError, match='depth'):
        author_document(replace(request, depth=9))
