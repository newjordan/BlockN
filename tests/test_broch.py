from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.broch import Broch, PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_broch_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=31, detail='concept', variant=VARIANTS[w == 17]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d))


def test_replay_growth_damage_and_glb(tmp_path):
    req = BuildRequest(product=PRODUCT, width=13.2, height=7, depth=14, seed=23, variant=VARIANTS[1])
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    tower = Broch(req)
    assert tower.layout != Broch(replace(req, seed=57)).layout
    assert len(tower.sections(3.68)) < len(Broch(replace(req, width=17)).sections(3.68))
    taller = build_document(replace(req, height=9))
    assert len(taller.placements) > len(doc.placements)
    cap = next(p for p in doc.placements if p.role == 'gallery_cap')
    threshold = next(p for p in doc.placements if p.role == 'threshold')
    radial_scale = req.depth/(2*tower.layout[0])
    entry_plug = replace(threshold, id='entry-plug', position=(0, .35, -tower.outer(.35)*radial_scale+.5))
    gallery_plug = replace(threshold, id='gallery-plug', position=(0, 3, (tower.outer(3)-1.06)*radial_scale))
    damaged = replace(doc, placements=[p for p in doc.placements if p != cap]+[entry_plug, gallery_plug])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'continuous_gallery_cap', 'open_radial_entry', 'open_intramural_gallery'}
    path = export_mesh_artifact(result.scene, tmp_path/'broch.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((13.2, 7, 14), abs=1e-5)
