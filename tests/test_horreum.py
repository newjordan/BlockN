from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.construction import craft_catalog
from core.architecture.horreum import PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', tuple(product(*SIZE.values())))
def test_horreum_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=23, detail='concept', variant=VARIANTS[width > 12]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    rules = result.document.metadata['horreum_rules']
    assert rules['cell_pitch'] < 4.45
    assert rules['cells_per_range'] >= (10 if depth == 45 else 3)


def test_replay_damage_and_export(tmp_path):
    assert PRODUCT in craft_catalog()['traditions']
    result = build(BuildRequest(product=PRODUCT, width=15, height=7, depth=18, seed=23))
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert build_document(replace(doc.request, seed=24)).metadata['horreum_rules']['eave_height'] != doc.metadata['horreum_rules']['eave_height']
    lintel = next(p for p in doc.placements if p.role == 'lintel')
    x, _, z = lintel.position
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != lintel.id] + [
        replace(lintel, role='wall', position=(x, 1, z)),
        replace(lintel, id='court-blocker', role='wall', position=(0, 1, z))])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'cell_lintels', 'open_loading_court', 'cell_door_clearance'}
    path = export_mesh_artifact(result.scene, tmp_path/'horreum.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((15, 7, 18), abs=1e-5)
