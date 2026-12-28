from dataclasses import replace
from itertools import product

import pytest

from core.architecture import BuildRequest
from core.architecture.historic import extent, roll_request
from core.architecture.palafito import DECK, PRODUCT, PROFILES, SIZE, VARIANTS, Palafito, rule_checks
from core.architecture.service import author_document


@pytest.mark.parametrize('profile,variant', tuple(zip(PROFILES, VARIANTS)))
@pytest.mark.parametrize('w,h,d', tuple(product(*SIZE.values())))
def test_tidal_house_size_extremes(profile, variant, w, h, d):
    req = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=42,
                       variant=variant, parameters={'gallery': profile})
    doc = author_document(req)
    lo, hi = extent(doc.placements)
    assert lo == pytest.approx((-w/2, 0, -d/2))
    assert hi == pytest.approx((w/2, h, d/2))
    _, _, _, x, z, stations, _ = Palafito(req).layout()
    assert stations[-2] == pytest.approx(z-1.22)
    assert max(b-a for a,b in zip(stations, stations[1:])) <= 2.1*1.12
    assert len([p for p in doc.placements if p.role == 'brace']) == 2*(len(stations)-1)
    assert all(p.position[1]+p.dimensions[1]/2 == pytest.approx(DECK-.24)
               for p in doc.placements if p.role == 'pile')
    side_lights = [p for p in doc.placements if p.role == 'glass' and abs(p.position[0]) > x-.01]
    assert all(p.dimensions[2] == pytest.approx(.68) for p in side_lights)
    assert all(check[1] for check in rule_checks(doc, None))


def test_growth_reroll_and_damage():
    req = BuildRequest(product=PRODUCT, seed=42, parameters={'gallery': PROFILES[0]})
    doc = author_document(req)
    assert doc.fingerprint() == author_document(req).fingerprint()
    assert len(Palafito(replace(req, depth=16)).layout()[5]) > len(Palafito(req).layout()[5])
    assert len({Palafito(replace(req, seed=s)).layout()[-1] for s in range(6)}) > 1
    assert all(check[1] for check in rule_checks(author_document(roll_request(PRODUCT, 63)), None))
    for role, failure in [('pile', 'paired_tidal_piles'), ('rail', 'waterside_frontage')]:
        damaged = replace(doc, placements=[p for p in doc.placements if p.role != role])
        assert [c[0] for c in rule_checks(damaged, None) if not c[1]] == [failure]
    obstruction = replace(doc.placements[0], id='obstruction', role='frame', dimensions=(.40, 1., .10),
                          position=(0, DECK+1, Palafito(req).layout()[5][-2]))
    blocked = replace(doc, placements=[*doc.placements, obstruction])
    assert [c[0] for c in rule_checks(blocked, None) if not c[1]] == ['gallery_access']
