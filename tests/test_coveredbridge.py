from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.construction import craft_catalog
from core.architecture.coveredbridge import Bridge, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.historic import roll_request
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_bridge_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                variant=VARIANTS[width > 5], seed=16, detail='concept'))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    assert all(block.mesh.is_volume for block in result.scene.blocks)
    rules = result.document.metadata['coveredbridge_rules']
    assert rules['lattice_pitch'] <= 1.034
    assert rules['lattice_modules'] >= (11 if depth == 12 else 42)


def test_replay_damage_and_glb(tmp_path):
    assert describe_product(PRODUCT)['architect_id'] == 'coveredbridge'
    assert PRODUCT in craft_catalog()['traditions']
    request = replace(roll_request(PRODUCT, 27, detail='concept'), width=5.9, height=6.4, depth=25.3)
    result = build(request)
    document = result.document
    assert result.quality.status == 'pass'
    assert document.fingerprint() == build(request).document.fingerprint()
    assert Bridge(request).layout() != Bridge(replace(request, seed=28)).layout()
    plank = next(p for p in document.placements if p.role == 'lattice')
    post = next(p for p in document.placements if p.role == 'portal')
    moved = replace(post, position=(0, post.position[1], 0))
    damaged = replace(document, metadata={}, placements=[p for p in document.placements
                      if p.id not in (plank.id, post.id)] + [moved])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'crossed_lattice', 'clear_crossing'}
    path = export_mesh_artifact(result.scene, tmp_path/'bridge.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((5.9, 6.4, 25.3), abs=1e-5)
