from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build, describe_product
from core.architecture.historic import roll_request, style_for
from core.architecture.tithebarn import MAX_BAY, PRODUCT, SIZE, VARIANTS, rule_checks


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_barn_envelope(width, height, depth):
    result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                variant=VARIANTS[int(height == 12)], seed=31, detail='concept'))
    assert result.quality.status == 'pass', [c.message for c in result.quality.checks if c.status == 'fail']
    assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
    assert all(block.mesh.is_volume for block in result.scene.blocks)
    rules = result.document.metadata['tithebarn_rules']
    assert rules['bays'] == (5 if depth == 16 else 15)
    assert rules['bay_span'] <= MAX_BAY


def test_catalog_replay_and_damage_detection():
    assert describe_product(PRODUCT)['architect_id'] == 'tithebarn'
    request = roll_request(PRODUCT, 9, detail='concept')
    document = build(request).document
    assert document.fingerprint() == build(request).document.fingerprint()
    assert document.fingerprint() != build(replace(request, seed=10)).document.fingerprint()
    _, form = style_for(PRODUCT)
    post = next(p for p in document.placements if p.role == 'post')
    damaged = replace(document, metadata={}, placements=[p for p in document.placements if p.id != post.id])
    moved = replace(post, position=(post.position[0], post.position[1], 0))
    damaged.placements.append(moved)
    assert {code for code, passed, *_ in rule_checks(damaged, form) if not passed} == {
        'arcade_grid', 'threshing_passage'}
