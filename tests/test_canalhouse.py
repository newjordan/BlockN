from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.canalhouse import CanalHouse, PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope_and_repetition(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=19, variant=VARIANTS[width == 8.4]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width,height,depth), abs=1e-5)
    roles = result.document.placements
    assert sum(p.role == 'tie' for p in roles) == (11 if depth == 8 else 26)
    levels = {(4.4, 9): 3, (4.4, 18): 6, (8.4, 9): 2, (8.4, 18): 5}
    assert sum(p.role == 'head' for p in roles) == 2*levels[width,height]*(3 if width == 4.4 else 4)
    front = [p for p in roles if p.role == 'coping' and p.parameters['face'] == -1]
    steps = sorted({p.position[1] for p in front})
    assert len(steps) == (5 if width == 4.4 else 9)
    assert steps[-1]+.085/2 == pytest.approx(height)


def test_seed_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, seed=17))
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    house = CanalHouse(doc.request)
    assert house.layout()[0] != CanalHouse(replace(doc.request, seed=12)).layout()[0]
    rafter = next(p for p in doc.placements if p.role == 'rafter')
    sash = next(p for p in doc.placements if p.role == 'sash')
    center = -house.w/2+house.w/(2*house.layout()[2])
    obstruction = replace(sash, id='blocked-entry', position=(center,1,-house.d/2+.16))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != rafter.id]+[obstruction])
    assert {code for code,ok,*_ in rule_checks(damaged, None) if not ok} == {
        'paired_roof_frames', 'clear_doorways'}
    path = export_mesh_artifact(result.scene,tmp_path/'canal-house.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((5.8,12.5,12), abs=1e-5)
