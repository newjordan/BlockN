from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.nilometer import Nilometer, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_nilometer_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                detail='concept', variant=VARIANTS[int(w == 8)]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w,h,d))


def test_nilometer_replay_growth_damage_and_glb(tmp_path):
    req = BuildRequest(product=PRODUCT, width=6.4, height=4.3, depth=16.2,
                       seed=23, variant=VARIANTS[1])
    result = build(req)
    assert result.quality.status == 'pass'
    doc = result.document
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    well = Nilometer(req)
    count, rise, run, _ = well.layout()
    assert Nilometer(replace(req, seed=81)).layout() != well.layout()
    assert Nilometer(replace(req, height=5.5)).layout()[0] > count
    assert Nilometer(replace(req, depth=23)).layout()[:3] == (count,rise,run)
    assert .15 <= rise <= .184 and .266 <= run <= .294
    first = next(p for p in doc.placements if p.role == 'tread')
    inlet = replace(first, id='blocked-inlet', position=(well.inlets()[0], .5, req.depth/2-.2))
    stair = replace(first, id='blocked-stair', position=(0, req.height+.2, -req.depth/2+.4))
    damaged = replace(doc, placements=[p for p in doc.placements if p != first]+[inlet,stair])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'nilometer_stair', 'nilometer_inlets', 'nilometer_approach'}
    path = export_mesh_artifact(result.scene, tmp_path/'nilometer.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((6.4,4.3,16.2), abs=1e-5)
