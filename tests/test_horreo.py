from dataclasses import replace
from itertools import product
import math

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.horreo import (FLOOR, Horreo, PRODUCT, SIZE, VARIANTS,
                                      build_document, rule_checks)
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                variant=VARIANTS[width == 3.5], seed=17, detail='concept'))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width,height,depth))
    caps = [p for p in result.document.placements if p.role == 'cap']
    feet = {(p.parameters['frame'],p.parameters['side']): p for p in result.document.placements if p.role == 'foot'}
    for cap in caps:
        foot = feet[cap.parameters['frame'],cap.parameters['side']]
        assert cap.dimensions[0] > foot.dimensions[0]
        assert cap.dimensions[2] > foot.dimensions[2]


def test_replay_growth_damage_and_export(tmp_path):
    req = BuildRequest(product=PRODUCT, width=2.8, height=4.3, depth=8,
                       seed=23, variant=VARIANTS[1])
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert Horreo(req).layout() != Horreo(replace(req,seed=54)).layout()
    assert len(Horreo(replace(req,depth=14)).layout()[1]) > len(Horreo(replace(req,depth=4.8)).layout()[1])
    x,grid,ridge,pitch = Horreo(req).layout()
    a,b = grid[:2]
    probe = a+.11+(b-a-.22)/math.ceil((b-a-.22)/.23)
    cap = next(p for p in doc.placements if p.role == 'cap')
    plug = replace(cap,id='vent-plug',role='gable',position=(x-.12,(FLOOR+ridge-pitch*x-.37)/2,probe))
    damaged = replace(doc,placements=[p for p in doc.placements if p != cap]+[plug])
    assert {code for code,ok,*_ in rule_checks(damaged,None) if not ok} == {'raised_supports','open_ventilation'}
    missing = replace(doc,placements=[p for p in doc.placements if p != cap])
    assert {code for code,ok,*_ in rule_checks(missing,None) if not ok} == {'raised_supports'}
    path = export_mesh_artifact(result.scene,tmp_path/'horreo.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((2.8,4.3,8),abs=1e-5)
