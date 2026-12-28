from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.hypocaust import Bath, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[height > 4]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))


def test_heat_path_and_export(tmp_path):
    request = BuildRequest(product=PRODUCT, width=6.4, height=4.8, depth=10.2,
                           seed=23, variant=VARIANTS[1])
    result = build(request)
    assert result.quality.status == 'pass'
    doc = result.document
    bath = Bath(doc.request)
    assert bath.compose().fingerprint() == doc.fingerprint()
    nx, nz, _ = bath.layout()
    assert Bath(replace(doc.request, seed=24)).layout() != bath.layout()
    wider, deeper, _ = Bath(replace(doc.request, width=9, depth=16)).layout()
    assert wider > nx and deeper > nz
    cap = next(p for p in doc.placements if p.role == 'cap')
    for position in ((0,.38,-5.1+.13), (3.2-.37,2,-5.1+.5*10.2/nz)):
        obstruction = replace(cap, id='obstruction', position=position)
        damaged = replace(doc, placements=[p for p in doc.placements if p != cap]+[obstruction])
        assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
            'pila_grid', 'heat_passages'}
    out = export_mesh_artifact(result.scene, tmp_path/'bath.glb')
    assert trimesh.load_scene(out).extents == pytest.approx((6.4, 4.8, 10.2), abs=1e-5)
