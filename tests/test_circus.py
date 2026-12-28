from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.circus import Circus, PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_circus_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=23, variant=VARIANTS[int(width > 44)]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    rules = result.document.metadata['circus_rules']
    assert rules["straight_bays_per_side"] >= (35 if depth == 190 else 12)
    assert rules['seating_rows'] == (10 if height == 5.5 else 19)
    assert rules['track_width_per_lane'] > 3


def test_circus_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=48, height=6.4, depth=112, seed=23))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert Circus(replace(doc.request, seed=29)).layout() != Circus(doc.request).layout()
    assert all(b.mesh.is_watertight and b.mesh.is_winding_consistent and b.mesh.volume > 0
               for b in result.scene.blocks)
    bench = next(p for p in doc.placements if p.role == 'bench')
    key = next(p for p in doc.placements if p.role == 'arch' and p.parameters['keystone'])
    obstacle = next(p for p in doc.placements if p.role == 'stall' and p.block_type == 'CUBE')
    damaged = replace(doc, metadata={}, placements=[p for p in doc.placements if p not in (bench, key)] + [
        replace(obstacle, id='obstruction', position=(3, 1, 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_cavea', 'clear_straights', 'starting_arches'}
    path = export_mesh_artifact(result.scene, tmp_path/'circus.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((48, 6.4, 112), abs=1e-5)
