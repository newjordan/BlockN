from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.chapterhouse import ChapterHouse, PRODUCT, SIZE, VARIANTS, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_chapterhouse_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, variant=VARIANTS[int(w == 14)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d))


def test_chapterhouse_rules_and_export(tmp_path):
    request = BuildRequest(product=PRODUCT, width=10, height=10, depth=11,
                           seed=23, variant=VARIANTS[1])
    result = build(request)
    doc = result.document
    assert doc.fingerprint() == ChapterHouse(doc.request).compose().fingerprint()
    architect = ChapterHouse(doc.request)
    assert architect.layout[1] != ChapterHouse(replace(doc.request, seed=24)).layout[1]
    larger = ChapterHouse(replace(doc.request, width=14, depth=14))
    larger_doc = larger.compose()
    for role in ('common', 'tile'):
        assert sum(p.role == role for p in larger_doc.placements) > sum(p.role == role for p in doc.placements)
    assert architect.opening(0) == larger.opening(0)
    assert {p.substance for p in doc.placements if p.role == 'tile'} == {'clay-roof-tile'}
    roles = ('pier','principal','voussoir')
    removed = [next(p for p in doc.placements if p.role == role) for role in roles]
    plug = replace(removed[0], id='blocked-entry', role='ashlar', position=(4.3,1.12,0))
    damaged = replace(doc, placements=[p for p in doc.placements if p not in removed]+[plug])
    assert {code for code, ok, *_ in rule_checks(damaged,None) if not ok} == {
        'chapterhouse_roof_frame','chapterhouse_arches','chapterhouse_central_pier','chapterhouse_entry'}
    path = export_mesh_artifact(result.scene,tmp_path/'chapter-house.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((10,10,11), abs=1e-5)
