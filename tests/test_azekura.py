from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.azekura import FLOOR, PRODUCT, SIZE, VARIANTS, Storehouse, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[height == 9]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))


def test_timber_courses_and_export(tmp_path):
    request = BuildRequest(product=PRODUCT, width=6.4, height=6.8, depth=8.1, seed=23,
                           variant=VARIANTS[1])
    result = build(request)
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    x,z,rise,_,courses,grid = Storehouse(request).layout()
    assert Storehouse(replace(request, height=9)).layout()[4] > courses
    assert len(Storehouse(replace(request, depth=11)).layout()[5]) > len(grid)
    assert Storehouse(replace(request, seed=24)).layout()[2] != rise
    back = [p for p in doc.placements if p.role == 'log' and p.parameters['face'] == 'back']
    assert back[0].dimensions[0] == pytest.approx(2*(x+.20))
    assert back[1].dimensions[0] < back[0].dimensions[0]
    assert all(block.mesh.is_watertight and block.mesh.volume > 0 for block in result.scene.blocks)
    blocker = replace(back[0], id='obstruction', role='jamb', position=(0,FLOOR+.8,-z))
    damaged = replace(doc, metadata={}, placements=[p for p in doc.placements if p != back[0]] + [blocker])
    assert {code for code, ok, *_ in rule_checks(damaged,None) if not ok} == {'azekura_courses','azekura_entry'}
    path = export_mesh_artifact(result.scene, tmp_path/'azekura.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((6.4,6.8,8.1), abs=1e-5)


def test_laps_and_reversed_cut(tmp_path):
    from scripts.azekura_plates import bearings

    result = build(BuildRequest(product=PRODUCT, seed=17))
    doc = result.document
    path = export_mesh_artifact(result.scene, tmp_path/'laps.glb')
    logs = [p for p in doc.placements if p.role == 'log']
    assert bearings(path) == (len(logs), 4*Storehouse(doc.request).layout()[4])
    # Flip a lap without changing its bounds: two upper halves now collide.
    log = next(p for p in logs if p.parameters['face'] == 'back')
    flipped = dict(log.parameters, vertices=[[x,-y,z] for x,y,z in log.parameters['vertices']],
                   faces=[f[::-1] for f in log.parameters['faces']])
    for broken in (replace(log, parameters=flipped), replace(log, block_type='CUBE')):
        damaged = replace(doc, placements=[broken if p == log else p for p in doc.placements])
        assert [(code, ids) for code, ok, _, _, ids in rule_checks(damaged, None) if not ok] == [
            ('azekura_courses', [log.id])]
