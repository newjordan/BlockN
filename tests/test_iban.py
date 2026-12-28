from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.construction import craft_catalog
from core.architecture.historic import roll_request
from core.architecture.iban import Longhouse, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_longhouse_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                variant=VARIANTS[width == 12], seed=16, detail='concept'))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    rules = result.document.metadata['iban_rules']
    assert rules['bay_run'] <= 3.65 * 1.12
    assert rules['gallery_width'] >= 2.65
    assert rules['family_bays'] >= (3 if depth == 14 else 17)


def test_longhouse_replay_damage_and_glb(tmp_path):
    assert describe_product(PRODUCT)['architect_id'] == 'iban'
    assert PRODUCT in craft_catalog()['traditions']
    request = replace(roll_request(PRODUCT, 23, detail='concept'), width=9.6, height=6.8, depth=30)
    result = build(request)
    document = result.document
    assert result.quality.status == 'pass'
    assert document.fingerprint() == build(request).document.fingerprint()
    house = Longhouse(request)
    assert house.layout() != Longhouse(replace(request, seed=24)).layout()
    assert len(house.layout()[-1]) < len(Longhouse(replace(request, depth=48)).layout()[-1])
    rafter = next(p for p in document.placements if p.role == 'rafter')
    panel = next(p for p in document.placements if p.role == 'screen')
    edge, division, _, frames = house.layout()
    moved = replace(panel, position=((division-edge)/2, house.floor+.8, 0))
    door = replace(panel, position=(division, house.floor+.8, (frames[0]+frames[1])/2))
    damaged = replace(document, metadata={}, placements=[
        p for p in document.placements if p.id not in (rafter.id, panel.id)] + [moved, door])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'rafter_grid', 'open_ruai', 'open_bilik_doors'}
    path = export_mesh_artifact(result.scene, tmp_path/'longhouse.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((9.6, 6.8, 30), abs=1e-5)
