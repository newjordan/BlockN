from dataclasses import replace
from itertools import product
from math import hypot

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.limekiln import PRODUCT, PROFILES, SIZE, VARIANTS, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_draw_passage_meets_open_pot_at_supported_size_limits(profile, variant, w, h, d):
    doc = author_document(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                       seed=71, variant=variant, parameters={'pot': profile}))
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2), abs=1e-5)
    assert hi == pytest.approx((w/2, h, d/2), abs=1e-5)
    assert sum(p.role == 'voussoir' for p in doc.placements) == 11
    rings = {}
    for p in doc.placements:
        x, y, z = p.position
        dx, dy, dz = p.dimensions
        # Straight centerline from the draw entrance to the chamber.
        assert not (abs(x) < dx/2 and abs(y-1) < dy/2 and z-dz/2 < 0)
        # No stone caps the vertical centerline above the hearth.
        assert not (abs(x) < dx/2 and abs(z) < dz/2 and y+dy/2 > .180001)
        if p.role in {'pot', 'coping'}:
            assert dy <= .280001
            radius = min(hypot(x+dx*v[0], z+dz*v[2]) for v in p.parameters['vertices'])
            rings.setdefault(p.parameters['course'], []).append(radius)
    radii = [min(row) for row in rings.values()]
    if profile == PROFILES[0]:
        assert radii == pytest.approx([radii[0]]*len(radii), abs=1e-6)
    else:
        assert radii[-1]-radii[0] == pytest.approx(.63, abs=1e-6)
        assert all(a < b for a, b in zip(radii, radii[1:]))
    assert all(check[1] for check in rule_checks(doc, None))


def test_seed_growth_and_missing_members():
    req = roll_request(PRODUCT, 71)
    doc = author_document(req)
    assert author_document(roll_request(PRODUCT, 71)).fingerprint() == doc.fingerprint()
    assert roll_request(PRODUCT, 72) != req
    small = author_document(replace(req, width=4.4, height=3.6))
    large = author_document(replace(req, width=8, height=7))
    assert sum(p.role == 'pot' for p in large.placements) > sum(p.role == 'pot' for p in small.placements)
    for role, code in [('voussoir', 'open_draw_arch'), ('coping', 'open_charging_pot')]:
        missing = next(p for p in doc.placements if p.role == role)
        damaged = replace(doc, placements=[p for p in doc.placements if p.id != missing.id])
        assert [check[0] for check in rule_checks(damaged, None) if not check[1]] == [code]
