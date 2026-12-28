from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.poldermill import PolderMill, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[width == 14]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    front = [p for p in result.document.placements if p.role in ('stock', 'rail', 'bar')]
    fixed = [p for p in result.document.placements if p.role in ('brick', 'plinth', 'cap', 'sill')]
    assert max(p.position[2]+p.dimensions[2]/2 for p in front) < min(
        p.position[2]-p.dimensions[2]/2 for p in fixed)
    assert min(p.position[1]-p.dimensions[1]/2 for p in front) > 0


def test_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=11.4, height=16.2, depth=5.6, seed=23))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert PolderMill(replace(doc.request, seed=54)).layout() != PolderMill(doc.request).layout()
    narrow = PolderMill(replace(doc.request,width=8)).layout()
    assert PolderMill(replace(doc.request,width=14)).layout()[-1] > narrow[-1]
    bar = next(p for p in doc.placements if p.role == 'bar')
    base = PolderMill(doc.request).layout()[2]
    plinth = next(p for p in doc.placements if p.role == 'sill')
    obstruction = replace(plinth, id='door-obstruction', position=(base-.28,1,.23))
    damaged = replace(doc, placements=[p for p in doc.placements if p != bar]+[obstruction])
    assert {code for code, ok, *_ in rule_checks(damaged,None) if not ok} == {'sail_frames','mill_door'}
    path = export_mesh_artifact(result.scene,tmp_path/'mill.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((11.4,16.2,5.6),abs=1e-5)
