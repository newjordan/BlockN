from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.campanile import Campanile, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[height > 14]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))


def test_open_bell_stages_and_export(tmp_path):
    request = BuildRequest(product=PRODUCT, width=6.4, height=19.3, depth=5.9, seed=23,
                           variant=VARIANTS[1])
    result = build(request)
    assert result.quality.status == 'pass'
    doc = result.document
    assert Campanile(doc.request).compose().fingerprint() == doc.fingerprint()
    assert Campanile(replace(doc.request, seed=24)).layout() != Campanile(doc.request).layout()
    tall = Campanile(replace(doc.request, height=28)).compose()
    assert sum(p.role == 'wall' for p in tall.placements) > sum(p.role == 'wall' for p in doc.placements)
    arches = [p for p in doc.placements if p.role == 'arch']
    for level in (1, 2, 3):
        assert len({p.parameters['bay'] for p in arches if p.parameters['level'] == level}) == level
    wall = next(p for p in doc.placements if p.role == 'wall' and p.block_type == 'CUBE')
    blocked = replace(wall, id='obstruction', position=(0, 1, -5.9/2+.36))
    damaged = replace(doc, placements=[p for p in doc.placements if p != arches[0]]+[blocked])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'campanile_arches', 'campanile_openings'}
    out = export_mesh_artifact(result.scene, tmp_path/'campanile.glb')
    assert trimesh.load_scene(out).extents == pytest.approx((6.4, 19.3, 5.9), abs=1e-5)
