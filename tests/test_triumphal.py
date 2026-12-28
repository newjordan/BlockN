from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.triumphal import PRODUCT, SIZE, VARIANTS, TriumphalArch, build_document, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_triumphal_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[int(w == 13)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d))


def test_triumphal_replay_growth_damage_and_export(tmp_path):
    req = BuildRequest(product=PRODUCT, width=9, height=11, depth=4.5, seed=23)
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    layout = TriumphalArch(req).layout()
    assert TriumphalArch(replace(req, depth=7)).layout()[-1] > layout[-1]
    assert TriumphalArch(replace(req, seed=24)).layout()[0] != layout[0]
    stone = next(p for p in doc.placements if p.role == 'voussoir')
    pier = next(p for p in doc.placements if p.role == 'pier')
    damaged = replace(doc, placements=[p for p in doc.placements if p != stone] +
                      [replace(pier, id='plug', position=(0, 1, 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'triumphal_barrel', 'triumphal_passage'}
    path = export_mesh_artifact(result.scene, tmp_path/'arch.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((9, 11, 4.5), abs=1e-5)
