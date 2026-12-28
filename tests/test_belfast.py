from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.belfast import Hangar, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.construction import craft_catalog
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_bowstring_envelope(w, h, d):
    model = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=21,
                               variant=VARIANTS[w == 32], detail='concept'))
    assert model.quality.status == 'pass', [c.code for c in model.quality.checks if c.status == 'fail']
    assert model.quality.metrics['bounds_size'] == pytest.approx((w,h,d))
    rules = model.document.metadata['belfast_rules']
    assert rules['bow_panels'] == (10 if w == 12 else 28)
    assert rules['frame_count'] >= d/4.62
    assert rules['portal_size'][1] >= 4.08


def test_replay_geometry_damage_and_glb(tmp_path):
    assert PRODUCT in craft_catalog()['traditions']
    request = BuildRequest(product=PRODUCT, width=18.5, height=8.7, depth=24.6, seed=21)
    model = build(request)
    doc = model.document
    assert model.quality.status == 'pass'
    assert doc.fingerprint() == build(request).document.fingerprint()
    assert Hangar(doc.request).layout() != Hangar(replace(doc.request, seed=22)).layout()
    web = next(p for p in doc.placements if p.role == 'web')
    pier = next(p for p in doc.placements if p.role == 'pier')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != web.id]
                      + [replace(pier, position=(0, 1, 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'bowstring_grid', 'clear_hangar'}
    glb = export_mesh_artifact(model.scene, tmp_path/'hangar.glb')
    assert trimesh.load_scene(glb).extents == pytest.approx((18.5,8.7,24.6), abs=1e-5)
