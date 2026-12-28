from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.staddle import FLOOR, Granary, PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=17, variant=VARIANTS[width == 7]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))


def test_rules_and_glb(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=5.4, height=5.3, depth=9.7, seed=23))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    _, grid, rise = Granary(doc.request).layout()
    assert len(Granary(replace(doc.request, depth=18)).layout()[1]) > len(grid)
    assert Granary(replace(doc.request, seed=24)).layout()[2] != rise
    cap = next(p for p in doc.placements if p.role == 'cap')
    for pos in ((0,.39,0), (0,FLOOR+.9,grid[0]-.08)):
        obstruction = replace(cap, id='obstruction', role='boarding', position=pos)
        damaged = replace(doc, metadata={}, placements=[p for p in doc.placements if p.id != cap.id] + [obstruction])
        assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'staddle_pairs', 'clear_granary'}
    path = export_mesh_artifact(result.scene, tmp_path/'granary.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((5.4, 5.3, 9.7), abs=1e-5)
