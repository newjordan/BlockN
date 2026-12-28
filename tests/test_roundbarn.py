from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.construction import craft_catalog
from core.architecture.io import export_mesh_artifact
from core.architecture.roundbarn import PRODUCT, SIZE, VARIANTS, build_document, rule_checks


@pytest.mark.parametrize('w,h,d', list(product(*SIZE.values())))
def test_round_barn_envelope(w, h, d):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=13,
                                variant=VARIANTS[int(d == 32)], detail='concept'))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d))
    rules = result.document.metadata['roundbarn_rules']
    assert rules['radial_bays'] == (12 if max(w, d) == 16 else 24)
    assert rules['shingle_courses'] > 10


def test_replay_openings_and_glb(tmp_path):
    assert PRODUCT in craft_catalog()['traditions']
    request = BuildRequest(product=PRODUCT, width=21, height=10.2, depth=18, seed=17,
                           variant=VARIANTS[1], detail='concept')
    result = build(request)
    assert result.quality.status == 'pass'
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    other = build_document(replace(doc.request, seed=18))
    assert doc.metadata['roundbarn_rules']['eave_height'] != other.metadata['roundbarn_rules']['eave_height']
    principal = next(p for p in doc.placements if p.role == 'principal')
    blocker = replace(principal, role='stone', position=(0, 1.2, -8.4), dimensions=(1, 2, .5))
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != principal.id] + [blocker])
    assert {name for name, ok, *_ in rule_checks(damaged, None) if not ok} == {'radial_frames', 'stock_entry'}
    glb = export_mesh_artifact(result.scene, tmp_path/'round-barn.glb')
    assert trimesh.load_scene(glb).extents == pytest.approx((21, 10.2, 18), abs=1e-5)
