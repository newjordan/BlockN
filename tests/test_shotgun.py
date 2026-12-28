from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest, build
from core.architecture.historic import roll_request
from core.architecture.service import compile_document
from core.architecture.shotgun import PRODUCT, SIZE, VARIANTS


@pytest.mark.parametrize('width,height,depth', list(product(*SIZE.values())))
def test_envelope(width, height, depth):
    for seed, variant in zip((17, 81), VARIANTS):
        result = build(BuildRequest(product=PRODUCT, width=width, height=height, depth=depth,
                                    seed=seed, variant=variant, detail='concept'))
        assert result.quality.status == 'pass', result.quality.checks
        assert result.quality.metrics['bounds_size'] == pytest.approx((width, height, depth))
        assert all(part.mesh.is_volume for part in result.scene.blocks)
        assert result.document.metadata['shotgun_rules']['rooms'] == (2 if depth == 11 else 7)


def test_deterministic_roll_and_damage_detection():
    request = roll_request(PRODUCT, 17, detail='concept')
    result = build(request)
    assert result.document.fingerprint() == build(request).document.fingerprint()
    assert result.document.fingerprint() != build(roll_request(PRODUCT, 18, detail='concept')).document.fingerprint()
    parts = result.document.placements
    partition = next(p for p in parts if p.role == 'partition')
    _, py, pz = partition.position
    blocking = replace(partition, position=(0.35, py, pz))
    damaged = replace(result.document, metadata={}, placements=[p for p in parts if p.id != partition.id])
    blocked = replace(damaged, placements=[*damaged.placements, blocking])
    for doc, code in ((damaged, 'room_chain'), (blocked, 'aligned_passage')):
        assert f'shotgun.{code}' in {c.code for c in compile_document(doc).quality.checks if c.status == 'fail'}
