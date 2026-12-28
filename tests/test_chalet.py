from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.chalet import MAX_BAY, PRODUCT, SIZE, VARIANTS, Chalet, rule_checks
from core.architecture.historic import roll_request, style_for


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_chalet_envelope(width, height, depth):
    request = BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                           variant=VARIANTS[int(height == 11)], seed=31, detail='concept')
    result = build(request)
    assert result.quality.status == 'pass', [(c.code, c.primitive_ids[:3]) for c in result.quality.checks
                                              if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    assert all(block.mesh.is_volume for block in result.scene.blocks)
    *_, xs, zs = Chalet(result.document.request).layout()
    assert len(xs) % 2 == 0
    assert max(b-a for stations in (xs, zs) for a, b in zip(stations, stations[1:])) <= MAX_BAY
    wall = [p for p in result.document.placements if p.role in {'course', 'glass', 'post'}]
    assert not any(abs(p.position[0]) < p.dimensions[0]/2 and
                   abs(p.position[1]-1.5) < p.dimensions[1]/2 and
                   abs(p.position[2]-zs[0]) < p.dimensions[2]/2 for p in wall)


def test_replay_and_damage_detection():
    assert describe_product(PRODUCT)['architect_id'] == 'chalet'
    request = roll_request(PRODUCT, 17, detail='concept')
    document = build(request).document
    assert document.fingerprint() == build(request).document.fingerprint()
    changed = build(replace(request, seed=18)).document
    assert document.metadata['chalet_rules']['side_overhang'] != changed.metadata['chalet_rules']['side_overhang']
    _, form = style_for(PRODUCT)
    rafter = next(p for p in document.placements if p.role == 'rafter')
    plank = next(p for p in document.placements if p.role == 'deck')
    remaining = [p for p in document.placements if p.id not in {rafter.id, plank.id}]
    remaining.append(replace(plank, position=(plank.position[0], plank.position[1], plank.position[2]-1)))
    damaged = replace(document, metadata={}, placements=remaining)
    assert {code for code, ok, *_ in rule_checks(damaged, form) if not ok} == {
        'rafter_grid', 'sheltered_gallery'}
