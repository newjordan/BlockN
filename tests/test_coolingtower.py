from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from core.architecture import BuildRequest
from core.architecture.coolingtower import PRODUCT, SUPPORTS, VARIANTS, rule_checks
from core.architecture.historic import extent, roll_request
from core.architecture.service import author_document


def vertices(p):
    return np.array(p.parameters['vertices'])*p.dimensions+p.position


@pytest.mark.parametrize('support,finish', list(product(SUPPORTS, VARIANTS)))
def test_open_hyperbolic_shell(support, finish):
    doc = author_document(BuildRequest(product=PRODUCT, seed=41, variant=finish,
                                       parameters={'support': support}))
    lo, hi = extent(doc.placements)
    assert np.array(hi)-lo == pytest.approx((34., 48., 34.))
    assert lo[1] == pytest.approx(0.)
    assert {p.substance for p in doc.placements} == {'cast-concrete'}
    assert all(ok for _, ok, *_ in rule_checks(doc, None))
    rules = doc.metadata['coolingtower_rules']
    ring = next(p for p in doc.placements if p.role == 'inlet_ring')
    assert vertices(ring)[:, 1].min() == pytest.approx(rules['inlet'])
    rakers = [p for p in doc.placements if p.role == 'raker']
    assert len(rakers) == rules['support_bays']*(2 if support == SUPPORTS[0] else 1)
    assert all(vertices(p)[:, 1].max() == pytest.approx(rules['inlet']) for p in rakers)
    shell = np.concatenate([vertices(p) for p in doc.placements if p.role == 'shell_lift'])
    y = shell[:, 1]
    radius = np.hypot(shell[:, 0], shell[:, 2])
    assert radius.min() > 8.  # The throat is hollow all the way up.
    outer = [radius[np.isclose(y, level)].max() for level in rules['levels']]
    neck = rules['levels'].index(rules['throat'])
    assert all(a > b for a, b in zip(outer[:neck], outer[1:neck+1]))
    assert all(a < b for a, b in zip(outer[neck:], outer[neck+1:]))


def test_growth_and_repeatable_control():
    req = roll_request(PRODUCT, 41)
    assert req == roll_request(PRODUCT, 41)
    small = author_document(replace(req, width=24., height=32., depth=24.))
    large = author_document(replace(req, width=64., height=90., depth=64.))
    a, b = (d.metadata['coolingtower_rules'] for d in (small, large))
    assert a['support_bays'] < b['support_bays']
    assert len(a['levels']) < len(b['levels'])
    assert max(np.diff(b['levels'])) <= 2.4+1e-9
    removed = next(p.id for p in small.placements if p.role == 'shell_lift')
    broken = replace(small, placements=[p for p in small.placements if p.id != removed])
    assert [code for code, ok, *_ in rule_checks(broken, None) if not ok] == ['complete_annular_pours']
