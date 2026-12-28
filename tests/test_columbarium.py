from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.columbarium import (BASE, HALF, PRODUCT, SIZE, VARIANTS, Columbarium,
                                           build_document, rule_checks)
from core.architecture.historic import roll_request
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=23, detail='concept', variant=VARIANTS[width == 9]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth), abs=1e-5)
    rules = result.document.metadata['columbarium_rules']
    assert rules['niche_rows'] == (2 if height == 2.6 else 5)
    assert rules['niche_bays'] >= 8
    assert rules['niches'] == rules['niche_rows'] * rules['niche_bays']


def test_replay_damage_and_export(tmp_path):
    request = BuildRequest(product=PRODUCT, width=4.8, height=2.9, depth=5.2, seed=23)
    result = build(request)
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert list(Columbarium(doc.request).layout()) != list(Columbarium(replace(doc.request, seed=0)).layout())
    assert all(list(Columbarium(roll_request(PRODUCT, seed)).layout()) for seed in range(20))
    arch = next(p for p in doc.placements if p.role == 'voussoir')
    liner = next(p for p in doc.placements if p.role == 'lining')
    _, a, b, face, _, _, _ = next(Columbarium(doc.request).layout())
    plug = replace(liner, id='plug', role='infill', position=((a+b)/2, BASE+.26, face+.12),
                   dimensions=(HALF, .10, .10))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {arch.id, liner.id}] + [plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'columbarium_arches', 'columbarium_liners', 'columbarium_clear_recesses'}
    path = export_mesh_artifact(result.scene, tmp_path / 'columbarium.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((4.8, 2.9, 5.2), abs=1e-5)
