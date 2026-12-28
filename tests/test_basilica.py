from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.basilica import Basilica, PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=23, variant=VARIANTS[width == 24]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))


def test_rules_and_glb(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=15.2, height=11.5, depth=26, seed=19))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    nave, eave, short = Basilica(doc.request).layout()
    assert Basilica(replace(doc.request, seed=20)).layout() != (nave, eave, short)
    assert len(Basilica(replace(doc.request, depth=50)).layout()[2]) > len(short)
    # Test daylight and open arcade at the first bay center, not merely role counts.
    mid = (short[0]+short[1])/2
    for y in (1.2, (eave*.67+.22+eave-.48)/2):
        for side in (-1, 1):
            assert not any(all(abs(v-c) < w/2 for v,c,w in zip((side*nave,y,mid),p.position,p.dimensions))
                           for p in doc.placements)
    rafter = next(p for p in doc.placements if p.role == 'rafter')
    wall = next(p for p in doc.placements if p.role == 'wall' and p.block_type == 'CUBE')
    damaged = replace(doc, metadata={}, placements=[p for p in doc.placements if p.id != rafter.id] + [
        replace(wall, id='obstruction', position=(0, 1, 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'basilica_frames', 'clear_nave'}
    path = export_mesh_artifact(result.scene, tmp_path/'basilica.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((15.2, 11.5, 26), abs=1e-5)
