from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.cistern import Cistern, PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           detail='concept', seed=17, variant=VARIANTS[height == 9])
    result = build(request)
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width,height,depth))


def test_groins_and_export(tmp_path):
    request = BuildRequest(product=PRODUCT, width=10.4, height=5.7, depth=13.7,
                           seed=23, variant=VARIANTS[1])
    result = build(request)
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    nx,nz,_,rise = Cistern(request).layout()
    assert Cistern(replace(request, depth=23)).layout()[1] > nz
    assert Cistern(replace(request, seed=24)).layout()[3] != rise
    bricks = [p for p in doc.placements if p.role == 'vault']
    assert len({tuple(p.parameters['bay']) for p in bricks}) == nx*nz
    assert all(b.mesh.is_watertight and b.mesh.is_winding_consistent and b.mesh.volume > 0
               for b in result.scene.blocks)
    door = -request.width/2+request.width/(2*nx)
    blocker = replace(bricks[0], id='obstruction', role='wall', position=(door,1,-request.depth/2))
    broken = replace(doc, metadata={}, placements=[p for p in doc.placements if p.id != bricks[0].id] + [blocker])
    assert {code for code, ok, *_ in rule_checks(broken,None) if not ok} == {'groin_courses','cistern_entry'}
    path = export_mesh_artifact(result.scene,tmp_path/'cistern.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((10.4,5.7,13.7), abs=1e-5)
