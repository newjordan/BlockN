from dataclasses import replace

import pytest

from core.architecture import BuildRequest, build
from core.architecture.azekura import PRODUCT, STAIR, rule_checks


@pytest.fixture(scope='module')
def store():
    result = build(BuildRequest(product=PRODUCT, depth=5, seed=17, parameters={'access_stair': True}))
    assert result.quality.status == 'pass', [c.code for c in result.quality.checks if c.status == 'fail']
    return result.document


def failures(doc, parts):
    return {code for code, ok, *_ in rule_checks(replace(doc, placements=parts), None) if not ok}


@pytest.mark.parametrize('role', STAIR)
def test_bearings(store, role):
    part = next(p for p in store.placements if p.role == role)
    rest = [p for p in store.placements if p != part]
    assert 'azekura_bearings' in failures(store, rest)
    x,y,z = part.position
    assert 'azekura_bearings' in failures(store, rest+[replace(part, position=(x,y+.1,z))])


def test_mis_cut_and_obstruction(store):
    string = next(p for p in store.placements if p.role == 'stringer')
    cut = replace(string, parameters=dict(string.parameters, faces=string.parameters['faces'][:-1]))
    assert 'azekura_bearings' in failures(store, [cut if p == string else p for p in store.placements])
    tread = next(p for p in store.placements if p.role == 'tread')
    x,y,z = tread.position
    block = replace(tread, id='bar', role='tie', position=(x,y+.9,z))
    assert failures(store, store.placements+[block]) == {'azekura_ascent'}
