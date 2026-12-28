from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.loggia import Loggia, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[height > 7]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width,height,depth))


def test_arcade_and_export(tmp_path):
    request = BuildRequest(product=PRODUCT,width=6.8,height=7.4,depth=16.2,seed=23,variant=VARIANTS[1])
    result = build(request)
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    layout = Loggia(doc.request).layout()
    assert len(Loggia(replace(doc.request,depth=32)).layout()[1]) > len(layout[1])
    assert Loggia(replace(doc.request,seed=24)).layout()[3] != layout[3]
    arch = next(p for p in doc.placements if p.role == 'arch')
    base = next(p for p in doc.placements if p.role == 'base')
    blocker = replace(base, id='blocker', position=(0,1,0))
    damaged = replace(doc, placements=[p for p in doc.placements if p != arch]+[blocker])
    assert {code for code,ok,*_ in rule_checks(damaged,None) if not ok} == {'loggia_arches','loggia_passage'}
    out = export_mesh_artifact(result.scene,tmp_path/'loggia.glb')
    assert trimesh.load_scene(out).extents == pytest.approx((6.8,7.4,16.2),abs=1e-5)
