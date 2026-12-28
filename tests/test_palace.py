from collections import defaultdict
from copy import copy

import numpy as np
import pytest

from core.architecture import BuildRequest
from core.architecture.chinese import FORMS, build_document, rule_checks
from scripts.palace_plates import solid


@pytest.fixture(scope='module')
def palace():
    doc = build_document(BuildRequest(product='chinese-palace-hall', detail='concept', seed=73))
    assert all(ok for _, ok, *_ in rule_checks(doc, FORMS["chinese-palace-hall"]))
    return doc


def test_rebates_remove_exactly_the_shared_volume(palace):
    pairs = defaultdict(list)
    for p in palace.placements:
        if 'lap' in p.parameters:
            pairs[p.parameters['set'], p.parameters['tier']].append(p)
    assert len(pairs) > 600
    for a, b in pairs.values():
        d = a.dimensions[1]/2
        for p in (a, b):
            mesh = solid(p)
            assert mesh.is_volume
            assert np.prod(p.dimensions) - mesh.volume == pytest.approx(d**3)
        assert np.argmin(a.dimensions) != np.argmin(b.dimensions)


def test_chamber_and_terrace(palace):
    parts = defaultdict(list)
    for p in palace.placements:
        parts[p.role].append(p)
    assert len(parts['coffer']) == len(parts['boss']) == 290
    assert len(parts['throne']) == 20
    assert min(solid(p).bounds[0,1] for p in parts['throne']) == pytest.approx(
        max(solid(p).bounds[1,1] for p in parts['dais']))
    pins = [p for p in parts['baluster_panel'] if p.parameters.get('part') == 'spindle']
    assert len(pins) == 256 and all(p.substance == 'marble' for p in pins)


@pytest.mark.parametrize('param,value,code', [('lap', -1, 'dougong_laps'), ('part', 'carrier', 'coffer_bearings')])
def test_lost_bearings(palace, param, value, code):
    broken = copy(palace)
    lost = next(p for p in palace.placements if p.parameters.get(param) == value)
    broken.placements = [p for p in palace.placements if p is not lost]
    checks = rule_checks(broken, FORMS['chinese-palace-hall'])
    assert code in {name for name, ok, *_ in checks if not ok}
