from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.redriver import DOOR, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_frame_extremes(w, h, d, profile):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=57,
                       variant=VARIANTS[profile == PROFILES[1]], parameters={'entry': profile})
    doc = author_document(req)
    low, high = extent(doc.placements)
    assert high-low == pytest.approx((w,h,d))
    assert {p.substance for p in doc.placements} == {'softwood', 'granite'}
    assert all(check[1] for check in rule_checks(doc, None))
    assert any(p.parameters.get('tenon') for p in doc.placements)
    door = [p for p in doc.placements if p.role == 'door']
    assert max(p.position[2]+p.dimensions[2]/2 for p in door)-min(
               p.position[2]-p.dimensions[2]/2 for p in door) == pytest.approx(DOOR-.02)


def test_seeded_roll_and_length_add_frames():
    req = roll_request(PRODUCT, 61)
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert doc.placements != author_document(replace(req, seed=62)).placements
    short, long = [author_document(replace(req, depth=d)) for d in SIZE['depth']]
    assert sum(p.role == 'tie' for p in long.placements) > sum(p.role == 'tie' for p in short.placements)
    broken = replace(doc, placements=[p for p in doc.placements if p.role != 'post'])
    assert not next(rule_checks(broken, None))[1]
