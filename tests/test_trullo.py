from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.trullo import PRODUCT, SIZE, VARIANTS, Trullo, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_trullo_envelope(width, height, depth):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           seed=19, variant=VARIANTS[width > 4])
    doc = build_document(request)
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    for axis, size in enumerate((width, height, depth)):
        lo = min(p.position[axis] - p.dimensions[axis]/2 for p in doc.placements)
        hi = max(p.position[axis] + p.dimensions[axis]/2 for p in doc.placements)
        assert hi - lo == pytest.approx(size, abs=1e-5)
    radius, eave, top, courses = Trullo(request).layout()
    assert (radius - .34)/courses <= .105
    assert (top - eave)/courses <= .20
    if max(width, depth) > 4:
        assert courses > Trullo(replace(request, width=4, depth=4)).layout()[-1]


def test_trullo_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, seed=17, variant=VARIANTS[1]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    assert Trullo(doc.request).layout() != Trullo(replace(doc.request, seed=12)).layout()
    slab = next(p for p in doc.placements if p.role == 'roof_slab')
    wall = next(p for p in doc.placements if p.role == 'wall')
    obstruction = replace(wall, id='blocked-entry', position=(0, 1, -2.4))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != slab.id]+[obstruction])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_cone', 'clear_entry'}
    path = export_mesh_artifact(result.scene, tmp_path / 'trullo.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((5.2, 5.1, 5.2), abs=1e-5)
