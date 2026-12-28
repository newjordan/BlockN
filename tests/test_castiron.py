from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.castiron import Loft, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.construction import craft_catalog
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_loft_envelope(w, h, d):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=21,
                           variant=VARIANTS[w == 33], detail='concept')
    model = build(request)
    assert model.quality.status == 'pass', [(c.code,c.message) for c in model.quality.checks if c.status == 'fail']
    assert model.quality.metrics['bounds_size'] == pytest.approx((w,h,d))
    rules = model.document.metadata['castiron_rules']
    assert rules['front_bays'] == (3 if w == 9 else 11)
    assert rules['depth_bays'] == (2 if d == 9 else 7)
    assert rules['storeys'] == (3 if h == 12 else 8)
    assert rules['entry_bay'] == rules['front_bays']//2


def test_replay_rule_damage_and_glb(tmp_path):
    assert PRODUCT in craft_catalog()['traditions']
    request = BuildRequest(product=PRODUCT, width=15.8, height=17.2, depth=13.5,
                           seed=21, variant=VARIANTS[1])
    model = build(request)
    assert model.quality.status == 'pass'
    doc = model.document
    assert doc.fingerprint() == build(request).document.fingerprint()
    assert Loft(doc.request).layout() != Loft(replace(doc.request, seed=22)).layout()
    column = next(p for p in doc.placements if p.role == 'column')
    sash = next(p for p in doc.placements if p.role == 'sash')
    front = Loft(doc.request).layout()[2][0]
    moved = replace(sash, position=(0,1,front))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {column.id,sash.id}]+[moved])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'stacked_columns', 'storefront_entry'}
    glb = export_mesh_artifact(model.scene, tmp_path/'loft.glb')
    assert trimesh.load_scene(glb).extents == pytest.approx((15.8,17.2,13.5), abs=1e-5)
