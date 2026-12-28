from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.catalancellar import Cellar, MAX_BAY, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.construction import craft_catalog
from core.architecture.historic import roll_request
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_cellar_envelope(width, height, depth):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           variant=VARIANTS[int(width > 8)], seed=8, detail='concept')
    result = build(request)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    assert all(block.mesh.is_volume for block in result.scene.blocks)
    rules = result.document.metadata['catalancellar_rules']
    assert rules['bay_length'] <= MAX_BAY
    assert rules['frames'] >= (4 if depth == 13 else 17)
    assert sum(p.role == 'arch' and p.parameters['keystone']
               for p in result.document.placements) == rules['frames']


def test_replay_rules_and_glb(tmp_path):
    assert describe_product(PRODUCT)['architect_id'] == 'catalancellar'
    assert PRODUCT in craft_catalog()['traditions']
    request = replace(roll_request(PRODUCT, 17, detail='concept'), width=11.6, height=8.3, depth=24.2)
    result = build(request)
    document = result.document
    assert result.quality.status == 'pass'
    assert document.fingerprint() == build(request).document.fingerprint()
    assert Cellar(request).layout()[-1] != Cellar(replace(request, seed=18)).layout()[-1]
    arch = next(p for p in document.placements if p.role == 'arch')
    pier = next(p for p in document.placements if p.role == 'pier')
    damaged = replace(document, placements=[p for p in document.placements if p.id not in {pier.id, arch.id}]
                      + [replace(pier, position=(0, 1., 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'diaphragm_arches', 'clear_nave'}
    target = export_mesh_artifact(result.scene, tmp_path/'cellar.glb')
    assert trimesh.load_scene(target).extents == pytest.approx((11.6, 8.3, 24.2), abs=1e-5)
