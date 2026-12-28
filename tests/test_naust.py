from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.naust import Naust, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_naust_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                detail='concept', variant=VARIANTS[w == 8],
                                parameters={'land-gable': 'louvered' if h == 4.7 else 'boarded'}))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d))


def test_replay_growth_damage_and_glb(tmp_path):
    req = BuildRequest(product=PRODUCT, width=6.4, height=5.9, depth=15.3, seed=23,
                       variant=VARIANTS[1], parameters={'land-gable': 'louvered'})
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    house = Naust(req)
    assert Naust(replace(req, seed=81)).layout() != house.layout()
    assert len(Naust(replace(req, depth=24)).layout()[1]) > len(house.layout()[1])
    assert house.runner_top(3) > house.runner_top(-3)
    assert doc.metadata['naust_rules']['land_gable'] == 'louvered'
    boarded = build_document(replace(req, parameters={'land-gable': 'boarded'}))
    assert boarded.fingerprint() != doc.fingerprint()
    assert len(boarded.placements) != len(doc.placements)
    runner = next(p for p in doc.placements if p.role == 'runner')
    pad = next(p for p in doc.placements if p.role == 'pad')
    plug = replace(pad, id='plug', position=(0,1.65,-4.8))
    damaged = replace(doc, placements=[p for p in doc.placements if p != runner]+[plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'naust_paired_runner', 'naust_open_haulway'}
    path = export_mesh_artifact(result.scene, tmp_path/'naust.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((6.4,5.9,15.3), abs=1e-5)
