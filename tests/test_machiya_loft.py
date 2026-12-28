from dataclasses import replace

import pytest

from core.architecture import BuildRequest, build
from core.architecture.grammar import Bounds
from core.architecture.machiya import PRODUCT, build_document, rule_checks


@pytest.fixture(scope='module')
def shop():
    result = build(BuildRequest(product=PRODUCT, height=6, seed=17, parameters={'loft': True}))
    assert result.quality.status == 'pass'
    return result.document


def test_bearings(shop):
    parts = [(p.role, Bounds.of(p)) for p in shop.placements]
    for role, b in parts:
        if role not in ('tread', 'runner', 'header', 'loft_board'):
            continue
        seats = [s for _, s in parts if abs(s.high[1]-b.low[1]) < 1e-6 and all(
            min(b.high[k], s.high[k])-max(b.low[k], s.low[k]) > .03 for k in (0, 2))]
        assert len(seats) >= 2
        axis = 2 if role in ('runner', 'tread') else 0
        assert min(s.low[axis] for s in seats) <= b.low[axis]+1e-6
        assert max(s.high[axis] for s in seats) >= b.high[axis]-1e-6


@pytest.mark.parametrize('role', ['case', 'tread', 'runner', 'header', 'loft_board', 'standard'])
def test_damage(shop, role):
    piece = next(p for p in shop.placements if p.role == role)
    rest = [p for p in shop.placements if p != piece]
    for added in ([], [replace(piece, position=(0, 3, -5))]):
        assert 'loft_stock' in failures(shop, rest+added)


def failures(shop, parts):
    return {k for k, ok, *_ in rule_checks(replace(shop, placements=parts), None) if not ok}


def test_sealed_well(shop):
    t = next(p for p in shop.placements if p.role == 'tread')
    x, y, z = t.position
    plug = replace(t, role='lintel', id='plug', position=(x, y+1, z))
    assert 'loft_ascent' in failures(shop, [*shop.placements, plug])
    with pytest.raises(ValueError, match='tie soffit'):
        build_document(replace(shop.request, height=4.4))
