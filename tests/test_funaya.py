from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.funaya import (PRODUCT, SCREENS, SIZE, VARIANTS, Funaya,
                                     rule_checks)
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.service import author_document


@pytest.mark.parametrize('screen,variant', list(product(SCREENS, VARIANTS)))
@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_endpoints(screen, variant, width, height, depth):
    req = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                       seed=42, variant=variant, parameters={'screen': screen})
    doc = author_document(req)
    low, high = extent(doc.placements)
    assert low == pytest.approx((-width/2, 0, -depth/2))
    assert high == pytest.approx((width/2, height, depth/2))
    assert not oversized(doc.placements)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    assert doc.metadata['funaya_rules']['slips'] == (1 if width == 4.4 else 3)
    assert sum(p.role == 'pane' for p in doc.placements) == (
        4*doc.metadata['funaya_rules']['slips'] if screen == SCREENS[1] else 0)


def test_seed_roll_and_damaged_frame():
    req = BuildRequest(product=PRODUCT, seed=42)
    doc = author_document(req)
    assert author_document(req).fingerprint() == doc.fingerprint()
    assert Funaya(req).layout() != Funaya(replace(req, seed=3)).layout()
    assert doc.metadata['funaya_rules']['slips'] == 2
    assert all(c[1] for c in rule_checks(author_document(roll_request(PRODUCT, 19)), None))
    post = next(p for p in doc.placements if p.role == 'post')
    edges, front, _, _, _ = Funaya(req).layout()
    moved = replace(post, position=((edges[0]+edges[1])/2, 1.2, front))
    damaged = replace(doc, placements=[moved if p.id == post.id else p for p in doc.placements])
    assert {c[0] for c in rule_checks(damaged, None) if not c[1]} == {
        'open_boat_slips', 'slip_frame_grid'}
    with pytest.raises(ValueError, match='height'):
        author_document(replace(req, height=8))
