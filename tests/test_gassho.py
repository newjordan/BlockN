from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.gassho import Farmhouse, PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, detail='concept', variant=VARIANTS[w == 10]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d))


def test_replay_growth_damage_and_export(tmp_path):
    req = BuildRequest(product=PRODUCT, width=8, height=10, depth=14, seed=23, variant=VARIANTS[1])
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert Farmhouse(replace(req, seed=83)).layout() != Farmhouse(req).layout()
    assert len(Farmhouse(replace(req, depth=24)).layout()[1]) > len(Farmhouse(req).layout()[1])
    rafter = next(p for p in doc.placements if p.role == 'rafter')
    board = next(p for p in doc.placements if p.role == 'board')
    x, grid, pitch = Farmhouse(req).layout()
    plug = replace(board, id='entry-plug', position=(0,1.5,grid[0]-.098))
    shutter = replace(board, id='light-plug', position=(.095,req.height-pitch*x+.01,grid[-1]+.098))
    damaged = replace(doc, placements=[p for p in doc.placements if p != rafter]+[plug,shutter])
    assert {code for code, ok, *_ in rule_checks(damaged,None) if not ok} == {
        'paired_principals', 'open_gable_entry', 'open_attic_lights'}
    path = export_mesh_artifact(result.scene,tmp_path/'farmhouse.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((8,10,14),abs=1e-5)
