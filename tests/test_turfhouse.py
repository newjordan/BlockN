from dataclasses import replace
from itertools import product

import pytest
import trimesh

from core.architecture import BuildRequest, build, describe_product
from core.architecture.construction import craft_catalog
from core.architecture.historic import roll_request
from core.architecture.io import export_mesh_artifact
from core.architecture.turfhouse import (
    MAX_FRAME_SPACING, MAX_SPAN, PRODUCT, SIZE, VARIANTS, TurfFarm, rule_checks,
)


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_turf_farm_envelope(width, height, depth):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           seed=19, detail='concept', variant=VARIANTS[int(height > 4)])
    result = build(request)
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    assert all(block.mesh.is_volume for block in result.scene.blocks)
    rules = result.document.metadata['turfhouse_rules']
    assert rules['gables'] == (2 if width == 8 else 7)
    assert rules['gable_span'] <= MAX_SPAN
    assert rules['frame_spacing'] <= MAX_FRAME_SPACING
    assert sum(p.role == 'glass' for p in result.document.placements) == rules['gables']-1


def test_replay_passages_and_glb(tmp_path):
    assert describe_product(PRODUCT)['architect_id'] == 'turfhouse'
    assert PRODUCT in craft_catalog()['traditions']
    request = replace(roll_request(PRODUCT, 17, detail='concept'), width=16.2, height=4.6, depth=8.1)
    result = build(request)
    document = result.document
    assert document.fingerprint() == build(request).document.fingerprint()
    farm = TurfFarm(document.request)
    changed = TurfFarm(replace(document.request, seed=18))
    assert farm.layout()[-1] != changed.layout()[-1]
    _, _, end, cuts, _, _ = farm.layout()
    entry = document.metadata['turfhouse_rules']['entry_gable']
    centre = (cuts[entry]+cuts[entry+1])/2
    assert not any(p.role in {'wall', 'boarding', 'footing', 'glass', 'trim'} and
                   all(abs(v-c) < s/2 for v, c, s in zip((centre, 1.2, -end+.08), p.position, p.dimensions))
                   for p in document.placements)
    rafter = next(p for p in document.placements if p.role == 'rafter')
    footing = next(p for p in document.placements if p.role == 'footing')
    damaged = replace(document, metadata={}, placements=[p for p in document.placements if p != rafter]
                      + [replace(footing, position=(cuts[1], .14, -end+1.45))])
    assert {code for code, ok, *_ in rule_checks(damaged, farm.form) if not ok} == {
        'rafter_pairs', 'cross_passage'}
    target = export_mesh_artifact(result.scene, tmp_path/'farm.glb')
    assert trimesh.load_scene(target).extents == pytest.approx((16.2, 4.6, 8.1), abs=1e-5)
