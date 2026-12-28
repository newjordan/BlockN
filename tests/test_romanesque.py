from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.io import export_mesh_artifact
from core.architecture.romanesque import PRODUCT, SIZE, VARIANTS, Chapel, build_document, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                detail='concept', seed=23, variant=VARIANTS[width > 6]))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    assert result.document.metadata['romanesque_rules']['nave_bays'] >= (10 if depth == 36 else 3)


def test_replay_damage_and_export(tmp_path):
    result = build(BuildRequest(product=PRODUCT, width=7.4, height=10.2, depth=17.8, seed=19))
    doc = result.document
    assert result.quality.status == 'pass'
    assert build_document(doc.request).fingerprint() == doc.fingerprint()
    assert Chapel(replace(doc.request, seed=20)).layout() != Chapel(doc.request).layout()
    arch = next(p for p in doc.placements if p.role == 'transverse_arch')
    block = next(p for p in doc.placements if p.role == 'wall' and p.block_type == 'CUBE')
    damaged = replace(doc, metadata={}, placements=[p for p in doc.placements if p.id != arch.id] + [
        replace(block, id='obstruction', position=(0, 1, 0))])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {'clear_nave', 'transverse_arches'}
    path = export_mesh_artifact(result.scene, tmp_path/'chapel.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((7.4, 10.2, 17.8), abs=1e-5)
