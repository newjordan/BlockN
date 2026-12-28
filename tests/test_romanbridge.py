from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.romanbridge import Bridge, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_bridge_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=19, detail='concept', variant=VARIANTS[width > 5]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)
    rules = result.document.metadata['romanbridge_rules']
    assert 3.2 < rules['clear_span'] < 5.4
    assert rules['bays'] >= (10 if depth == 66 else 3)


def test_bridge_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=6.5, height=8, depth=32, seed=17))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    bridge = Bridge(doc.request)
    assert bridge.layout() != Bridge(replace(doc.request, seed=0)).layout()
    _, pitch, _, _ = bridge.layout()
    stone = next(p for p in doc.placements if p.role == 'barrel')
    pier = next(p for p in doc.placements if p.role == 'pier')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != stone.id] + [
        replace(pier, id='obstruction', position=(0, 1, -16 + .7 + pitch/2))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_barrels', 'clear_waterways'}
    path = export_mesh_artifact(result.scene, tmp_path / 'roman-bridge.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((6.5, 8, 32), abs=1e-5)
