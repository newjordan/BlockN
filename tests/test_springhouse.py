from dataclasses import replace
from itertools import product

import pytest

from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document
from core.architecture.springhouse import CHANNELS, PRODUCT, VARIANTS


def build(size, channels, variant=VARIANTS[0], seed=41):
    doc = author_document(BuildRequest(product=PRODUCT, width=size[0], height=size[1],
                                       depth=size[2], variant=variant, seed=seed,
                                       parameters={'channels': channels}))
    lo, hi = extent(doc.placements)
    assert hi-lo == pytest.approx(size)
    assert not [c.code for c in historic_checks(doc) if c.status != 'pass']
    return doc


@pytest.mark.parametrize('channels,variant', list(product(CHANNELS, VARIANTS)))
def test_style_and_finish(channels, variant):
    parts = build((4.6, 3.9, 6.8), channels, variant).placements
    twin = channels == CHANNELS[1]
    assert len({p.position[0] for p in parts if p.role == 'curb'}) == (4 if twin else 2)
    assert sum(p.role == 'lintel' for p in parts) == (5 if twin else 3)
    assert {p.substance for p in parts if p.role == 'covering'} == {
        'cedar' if variant == VARIANTS[1] else 'slate'}


def test_scaling_and_seed():
    small = build((3.8, 3.5, 4.4), CHANNELS[1]).placements
    large = build((6, 4.8, 10), CHANNELS[1]).placements
    for role in ('wall', 'rafter', 'covering', 'curb'):
        assert sum(p.role == role for p in small) < sum(p.role == role for p in large)
    rerolled = build((3.8, 3.5, 4.4), CHANNELS[1], seed=7).placements
    assert [p.position for p in small if p.role == 'rafter'] != [
        p.position for p in rerolled if p.role == 'rafter']
    assert roll_request(PRODUCT, 7) == roll_request(PRODUCT, 7)


def test_checks_reject_obstructed_channel():
    doc = build((3.8, 3.5, 4.4), CHANNELS[0])
    curb = next(p for p in doc.placements if p.role == 'curb')
    doc.placements[doc.placements.index(curb)] = replace(curb, position=(-.9, *curb.position[1:]))
    assert next(c for c in historic_checks(doc) if c.code == 'springhouse.through_channels').status == 'fail'
