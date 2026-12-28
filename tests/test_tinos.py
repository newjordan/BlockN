from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.tinos import Dovecote, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[width == 8]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))


def test_slots_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=4.8, height=5.8, depth=4.2, seed=23))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    other = build_document(replace(doc.request, seed=54))
    assert [p.position for p in other.placements if p.role == 'perch'] != [
        p.position for p in doc.placements if p.role == 'perch']
    x,z,floor,roof,rows,band,faces = Dovecote(doc.request).layout()
    assert Dovecote(replace(doc.request,height=8)).layout()[4] > rows
    wide = Dovecote(replace(doc.request,width=8))
    assert len(list(wide.entries(wide.layout()[-1][0],floor,rows,band))) > len(list(Dovecote(doc.request).entries(faces[0],floor,rows,band)))
    perch = next(p for p in doc.placements if p.role == 'perch')
    blocked = replace(perch,id='obstruction',role='wall',position=(perch.position[0],floor+.345,-z+.16))
    damaged = replace(doc, placements=[p for p in doc.placements if p != perch]+[blocked])
    assert {code for code, ok, *_ in rule_checks(damaged,None) if not ok} == {'landing_perches','open_entries'}
    path = export_mesh_artifact(result.scene,tmp_path/'dovecote.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((4.8,5.8,4.2),abs=1e-5)
