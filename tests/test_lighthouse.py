from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.construction import craft_catalog
from core.architecture.io import export_mesh_artifact
from core.architecture.lighthouse import Lighthouse, PRODUCT, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_lighthouse_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                variant=VARIANTS[w == 8], seed=17, detail='concept'))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d))
    rules = result.document.metadata['lighthouse_rules']
    assert 0.16 <= rules['stair_rise'] <= 0.175
    assert 0 < rules['neck_to_base'] < 1
    assert rules['courses'] >= (h-3.55-Lighthouse.base)/(.39*1.10)
    assert max(p.dimensions[1] for p in result.document.placements if p.role == 'ashlar') <= .429 + 1e-8


def test_lighthouse_replay_openings_damage_and_export(tmp_path):
    assert PRODUCT in craft_catalog()['traditions']
    request = BuildRequest(product=PRODUCT, width=6.8, height=21, depth=6.8, seed=17)
    model = build(request)
    doc = model.document
    assert model.quality.status == 'pass'
    assert doc.fingerprint() == build(request).document.fingerprint()
    assert Lighthouse(doc.request).layout() != Lighthouse(replace(doc.request, seed=18)).layout()
    stone, step = (next(p for p in doc.placements if p.role == role) for role in ('lintel', 'tread'))
    masonry = list(Lighthouse(doc.request).masonry())
    assert min(a for role, _, a, b, lo, hi in masonry if lo == Lighthouse.base) > 0
    assert not any(abs(p.position[2]) < .45 and p.position[0] > 2.6 and p.position[1] < 2.2
                   for p in doc.placements if p.role == 'ashlar')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id not in {stone.id, step.id}])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'bonded_opening_courses', 'spiral_rise'}
    glb = export_mesh_artifact(model.scene, tmp_path/'lighthouse.glb')
    assert trimesh.load_scene(glb).extents == pytest.approx((6.8, 21, 6.8), abs=1e-5)
