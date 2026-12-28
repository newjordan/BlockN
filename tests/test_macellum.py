from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.macellum import Macellum, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_macellum_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=31, detail='concept', variant=VARIANTS[w == 30]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d))


def test_replay_growth_damage_and_glb(tmp_path):
    req = BuildRequest(product=PRODUCT, width=20.8, height=6.7, depth=24.2,
                       seed=23, variant=VARIANTS[1])
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    inner, grid, radius, eave, columns = Macellum(req).layout
    assert Macellum(replace(req, seed=8)).layout[2:4] != (radius,eave)
    assert len(Macellum(replace(req, depth=40)).layout[1]) > len(grid)
    assert Macellum(replace(req, width=29, depth=32)).layout[-1] > columns
    drum = next(p for p in doc.placements if p.role == 'drum')
    plug = replace(drum, id='plug', role='shop_wall', position=(inner+.2,1.4,(grid[0]+grid[1])/2))
    damaged = replace(doc, placements=[p for p in doc.placements if p != drum]+[plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'tholos_drum_courses', 'open_market_access'}
    path = export_mesh_artifact(result.scene, tmp_path/'market.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((20.8,6.7,24.2), abs=1e-5)
