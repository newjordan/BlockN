from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.canalbridge import PRODUCT, PROFILES, SIZE, VARIANTS, build_document, rule_checks
from core.architecture.io import export_mesh_artifact


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_bridge_envelope_and_open_canal(w, h, d, profile):
    result = build(BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=23,
                                variant=VARIANTS[w == 4.8], parameters={'arch-profile': profile}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=2e-6)
    doc = result.document
    rules = doc.metadata['canalbridge_rules']
    bottom_members = [p for p in doc.placements if p.position[1]-p.dimensions[1]/2 < .55]
    for p in bottom_members:
        assert abs(p.position[2])-p.dimensions[2]/2 >= rules['clear_span']/2-2e-6
    levels = sorted({round(p.position[1]+p.dimensions[1]/2, 8)
                     for p in doc.placements if p.role == 'tread'})
    assert len(levels) == rules['steps_per_side']+1
    assert 0 < rules['tread_rise'] <= .155
    assert [b-a for a, b in zip(levels, levels[1:])] == pytest.approx(
        [rules['tread_rise']]*rules['steps_per_side'], abs=2e-8)


def test_catalog_replay_damage_and_glb(tmp_path):
    assert describe_product(PRODUCT)['architect_id'] == 'canalbridge'
    result = build(BuildRequest(product=PRODUCT, seed=23, parameters={'arch-profile': PROFILES[1]}))
    doc = result.document
    assert doc.fingerprint() == build_document(doc.request).fingerprint()
    assert doc.fingerprint() != build_document(replace(doc.request, seed=24)).fingerprint()
    stone = next(p for p in doc.placements if p.role == 'voussoir')
    damaged = replace(doc, placements=[p for p in doc.placements if p.id != stone.id])
    check = next(rule_checks(damaged, None))
    assert not check[1] and check[-1] == [stone.id]
    path = export_mesh_artifact(result.scene, tmp_path/'bridge.glb')
    assert trimesh.load_scene(path).extents == pytest.approx((3.2, 4.1, 11), abs=2e-6)
