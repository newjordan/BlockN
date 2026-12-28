from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.members import oversized
from core.architecture.quonset import PRODUCT, PROFILES, SIZE, VARIANTS, Quonset, rule_checks, sheet
from core.architecture.service import author_document


@pytest.mark.parametrize('access,finish', list(product(PROFILES, VARIANTS)))
@pytest.mark.parametrize('width,height,depth', [(6., 3.6, 6.), (14., 7., 27.)])
def test_shell_and_access(access, finish, width, height, depth):
    req = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                       variant=finish, seed=12, parameters={'access': access})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-width/2, 0., -depth/2))
    assert hi == pytest.approx((width/2, height, depth/2))
    arc, bays, entrances = Quonset(req).layout()
    assert len(entrances) == 1 + (access == 'drive-through')
    assert {p.parameters['face'] for p in doc.placements if p.role == 'header'} == set(entrances)
    assert all(check[1] for check in rule_checks(doc, None))
    assert not oversized(doc.placements)
    mesh = sheet(arc, 0, depth/bays)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0


def test_length_adds_bays_and_missing_sheet_is_detected():
    req = roll_request(PRODUCT, 31)
    assert req == roll_request(PRODUCT, 31)
    short, long = [Quonset(replace(req, depth=d)).layout()[1] for d in SIZE['depth']]
    assert long > short
    doc = author_document(req)
    sheet_id = next(p.id for p in doc.placements if p.role == 'shell')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != sheet_id])
    assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == ['continuous_corrugation']
