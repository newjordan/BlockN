from collections import Counter
from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent
from core.architecture.qufl import DOOR, PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('w,h,d,cellar,variant', list(product(*SIZE.values(), PROFILES, VARIANTS)))
def test_qufl_size_and_sections(w, h, d, cellar, variant):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       seed=53, variant=variant, parameters={'cellar': cellar}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    counts = Counter(p.role for p in doc.placements)
    steps = 1 if cellar == PROFILES[0] else 3
    assert counts['step'] == steps
    assert counts['lintel'] == 1
    assert all(p.dimensions[0] == pytest.approx(DOOR) for p in doc.placements if p.role == 'step')
    assert all(check[1] for check in rule_checks(doc, None))


def test_qufl_growth_seed_and_blocked_hatch():
    req = BuildRequest(product=PRODUCT, seed=53, depth=4.)
    short = author_document(req)
    long = author_document(replace(req, depth=9.))
    assert short.fingerprint() == author_document(req).fingerprint()
    assert short.fingerprint() != author_document(replace(req, seed=54)).fingerprint()
    count = lambda doc: sum(p.role == 'joist' for p in doc.placements)
    assert count(long) > count(short)
    lintel = next(p for p in short.placements if p.role == 'lintel')
    x,y,z = lintel.position
    plug = replace(lintel, role='wall', position=(x,y-.45,z))
    damaged = replace(short, placements=(*short.placements, plug))
    assert not next(rule_checks(damaged, None))[1]
