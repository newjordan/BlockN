from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.najdi import Najdi, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_najdi_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[int(w == 19)], detail='concept'))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d))


def test_najdi_replay_growth_damage_and_glb(tmp_path):
    req = BuildRequest(product=PRODUCT, width=13.4, height=4.6, depth=16.2,
                       seed=23, variant=VARIANTS[1])
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    layout = Najdi(req).layout()
    bigger = Najdi(replace(req, width=19, depth=23)).layout()
    assert len(bigger[-1]) > len(layout[-1]) and len(bigger[-2]) > len(layout[-2])
    assert layout[0]-layout[2] == pytest.approx(bigger[0]-bigger[2])
    assert Najdi(replace(req, seed=81)).layout() != layout

    post = next(p for p in doc.placements if p.role == 'post')
    court = replace(post, id='blocked-court', position=(0, .5, 0))
    entry = replace(post, id='blocked-entry', position=(0, .5, -req.depth/2+.23))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != post.id]+[court,entry])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'najdi_gallery', 'najdi_open_court', 'najdi_entry'}
    path = export_mesh_artifact(result.scene, tmp_path/'najdi.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((13.4,4.6,16.2), abs=1e-5)
