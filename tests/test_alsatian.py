from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.alsatian import PRODUCT, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.construction import craft_catalog
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_market_hall_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                seed=19, detail='concept', variant=VARIANTS[depth > 9]))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    assert result.document.metadata['alsatian_rules']['arcade_bays'] in (
        (3,) if depth == 9 else (11, 12, 13))


def test_replay_damage_and_export(tmp_path):
    assert PRODUCT in craft_catalog()['traditions']
    result = build(BuildRequest(product=PRODUCT, width=8.6, height=9.4, depth=19.2, seed=21))
    assert result.quality.status == 'pass'
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    another = build_document(replace(doc.request, seed=22))
    assert another.metadata['alsatian_rules']['arcade_soffit'] != doc.metadata['alsatian_rules']['arcade_soffit']
    post = next(p for p in doc.placements if p.role == 'post')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != post.id] + [
        replace(post, role='stud', position=(0, 1, 0))])
    assert {name for name, passed, *_ in rule_checks(damaged, None) if not passed} == {
        'post_pairs', 'open_market_aisle'}
    path = export_mesh_artifact(result.scene, tmp_path/'market.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((8.6, 9.4, 19.2), abs=1e-5)
