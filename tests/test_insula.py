from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.construction import craft_catalog
from core.architecture.insula import PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=23, detail='concept', variant=VARIANTS[width > 9]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    rules = result.document.metadata['insula_rules']
    assert rules['shop_bays'] >= (7 if width == 28 else 3)
    assert rules['storeys'] >= (5 if height == 18 else 2)


def test_replay_damage_export(tmp_path):
    assert PRODUCT in craft_catalog()['traditions']
    result = build(BuildRequest(product=PRODUCT, width=14, height=12, depth=9, seed=23))
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert build_document(replace(doc.request, seed=24)).metadata['insula_rules']['eave_height'] != doc.metadata['insula_rules']['eave_height']
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    rafter = next(p for p in doc.placements if p.role == 'rafter')
    x, _, z = lintel.position
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {lintel.id, rafter.id}] + [
        replace(lintel, role='brick', position=(x, 1, z))])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'opening_lintels', 'open_facade', 'paired_rafters'}
    path = export_mesh_artifact(result.scene, tmp_path/'insula.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((14, 12, 9), abs=1e-5)
