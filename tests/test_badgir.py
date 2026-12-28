from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.badgir import Badgir, PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[width == 10]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))


def test_rules_and_glb(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=7.4, height=10.1, depth=8.3, seed=23))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    roof, cuts, sill = Badgir(doc.request).layout()
    assert len(Badgir(replace(doc.request, width=10)).layout()[1]) > len(cuts)
    assert Badgir(replace(doc.request, seed=24)).layout() != (roof, cuts, sill)
    pier = next(p for p in doc.placements if p.role == 'pier')
    blockage = replace(pier, id='obstruction', role='wall',
                       position=((cuts[0]+cuts[1])/2, roof, .46))
    damaged = replace(doc, metadata={}, placements=[p for p in doc.placements if p.id != pier.id] + [blockage])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'intake_piers', 'clear_airways'}
    path = export_mesh_artifact(result.scene, tmp_path/'badgir.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((7.4, 10.1, 8.3), abs=1e-5)
