from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.flyingbuttress import PRODUCT, SIZE, VARIANTS, FlyingButtress, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_flying_buttress_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d,
                                seed=23, variant=VARIANTS[int(w == 16)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)


def test_growth_replay_damage_and_export(tmp_path):
    req = BuildRequest(product=PRODUCT, width=12.4, height=11.3, depth=15.8,
                       seed=23, variant=VARIANTS[1])
    result = build(req)
    doc = result.document
    assert result.quality.status == 'pass'
    assert doc.fingerprint() == FlyingButtress(doc.request).compose().fingerprint()
    bays, x, _, count = FlyingButtress(req).layout()
    assert len(FlyingButtress(replace(req, depth=25)).layout()[0]) > len(bays)
    assert FlyingButtress(replace(req, width=16)).layout()[3] > count
    assert any(FlyingButtress(replace(req, seed=seed)).layout()[0] != bays for seed in range(10))
    flyer = next(p for p in doc.placements if p.role == 'flyer')
    assert flyer.substance == 'sandstone'
    a, b = bays[0]
    plug = replace(doc.placements[0], id='plug', position=(x, 1, (a+b)/2))
    damaged = replace(doc, placements=[p for p in doc.placements if p != flyer]+[plug])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'flyer_courses', 'nave_openings'}
    path = export_mesh_artifact(result.scene, tmp_path/'nave.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((12.4, 11.3, 15.8), abs=1e-5)
