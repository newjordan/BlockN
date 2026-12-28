from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request
from core.architecture.reykjavik import (PITCH, PRODUCT, ROOFS, SIZE, VARIANTS,
                                         Townhouse, folded_sheet, rule_checks)


@pytest.mark.parametrize('w,h,d,roof', list(product(*SIZE.values(), ROOFS)))
def test_envelope_corners(w, h, d, roof):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=63, parameters={'roof': roof}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d+.37))
    assert all(block.mesh.is_volume for block in result.scene.blocks)


@pytest.mark.parametrize('roof,variant', list(product(ROOFS, VARIANTS)))
def test_finish_and_roof_independent(roof, variant):
    result = build(BuildRequest(product=PRODUCT, variant=variant, parameters={'roof': roof}))
    assert result.quality.status == 'pass'
    house = Townhouse(result.document.request)
    other = Townhouse(replace(result.document.request, parameters={'roof': ROOFS[1]}))
    assert house.layout()[3]/other.layout()[3] == pytest.approx(.69/.95 if roof == ROOFS[0] else 1)


def test_sheet_pitch_and_clip():
    sheet = folded_sheet(.012, .510, 0, lambda u: 0, lambda u: 2, lambda u,v,t: (u,t,v))
    assert sheet.is_volume
    peaks = np.unique(sheet.vertices[np.isclose(sheet.vertices[:,2], .020), 0])
    assert np.diff(peaks) == pytest.approx([PITCH]*3)
    assert sheet.bounds[:,0] == pytest.approx((.012, .510))


def test_catalog_seeding_and_damage():
    assert describe_product(PRODUCT)['architect_id'] == 'reykjavik'
    req = roll_request(PRODUCT, 44)
    doc = Townhouse(req).compose()
    assert doc.fingerprint() == Townhouse(req).compose().fingerprint()
    assert Townhouse(req).layout()[3] != Townhouse(replace(req, seed=45)).layout()[3]
    assert Townhouse(replace(req, width=16)).layout()[4] != Townhouse(replace(req, width=6.5)).layout()[4]
    damaged = replace(doc, placements=[p for p in doc.placements if p.role != 'ridge'])
    assert {c[0] for c in rule_checks(damaged, None) if not c[1]} == {'reykjavik_roof_skins'}
