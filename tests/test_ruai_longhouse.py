from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.longhouse import CLEAR, HEAD, FLOOR, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope_and_gallery(w, h, d, profile):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       parameters={'gallery': profile}, seed=42,
                                       variant=VARIANTS[PROFILES.index(profile)]))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=1e-6)
    assert hi == pytest.approx((w/2, h, d/2))
    assert all(check[1] for check in rule_checks(doc, None))
    assert any(p.role == 'rail' for p in doc.placements) == (profile == PROFILES[1])


def test_growth_seed_and_blocked_entry():
    request = BuildRequest(product=PRODUCT, depth=8, seed=42)
    short = author_document(request)
    assert short.fingerprint() == author_document(request).fingerprint()
    assert short.fingerprint() != author_document(replace(request, seed=43)).fingerprint()
    count = lambda doc: sum(p.role == 'header' for p in doc.placements)
    assert count(author_document(replace(request, depth=22))) > count(short)
    header = next(p for p in short.placements if p.role == 'header')
    x, _, z = header.position
    plug = replace(header, id='test.plug', role='siding',
                   position=(x, FLOOR+HEAD/2, z), dimensions=(.10, HEAD, CLEAR))
    broken = replace(short, placements=(*short.placements, plug))
    assert [c[0] for c in rule_checks(broken, None) if not c[1]] == ['family_entries']
