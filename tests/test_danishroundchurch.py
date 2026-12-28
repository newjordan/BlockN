from collections import Counter
from itertools import product

import pytest

from core.architecture.danishroundchurch import HEAD, PRODUCT, PROFILES, VARIANTS, RoundChurch, rule_checks
from core.architecture.historic import extent, historic_checks, roll_request
from core.architecture.schema import BuildRequest
from core.architecture.service import author_document


def build(profile, finish, size=(9., 11., 13.), seed=41):
    return author_document(BuildRequest(product=PRODUCT, seed=seed, variant=finish,
                                        width=size[0], height=size[1], depth=size[2],
                                        parameters={'cone-profile': profile}))


@pytest.mark.parametrize('profile,finish', list(product(PROFILES, VARIANTS)))
def test_independent_profile_and_finish(profile, finish):
    doc = build(profile, finish)
    _, _, _, eave = RoundChurch(doc.request).layout()
    assert eave == pytest.approx(11.-.22-4.5*(.72 if profile == PROFILES[0] else 1.04))
    shake = next(p for p in doc.placements if p.role == 'shake')
    assert shake.material == ((119,114,101,255) if finish == VARIANTS[0] else (65,53,47,255))
    assert all(c.status == 'pass' for c in historic_checks(doc))


def test_scaling_retains_open_nave_and_portals():
    counts = []
    for size in ((7., 9., 10.), (12., 16., 19.)):
        doc = build(PROFILES[1], VARIANTS[0], size)
        lo, hi = extent(doc.placements)
        assert hi-lo == pytest.approx(size, abs=2e-6)
        assert all(c.status == 'pass' for c in historic_checks(doc))
        _, wall, center, _ = RoundChurch(doc.request).layout()
        for x, y, z in ((0., 1.2, center), (.50, HEAD-.02, center-wall+.35),
                        (.80, 2.32, center+wall-.35), (0., 1.5, size[2]/2-.55)):
            assert not any(all(abs(v-c)<d/2-1e-6 for v,c,d in zip((x,y,z),p.position,p.dimensions))
                           for p in doc.placements if p.role in ('drum','jamb_head','chancel'))
        counts.append(Counter(p.role for p in doc.placements))
    assert all(counts[0][role] < counts[1][role] for role in ('drum','chancel','rafter','shake'))


def test_seed_and_missing_structural_members():
    request = roll_request(PRODUCT, 83)
    assert request == roll_request(PRODUCT, 83)
    doc = author_document(request)
    assert doc.placements == author_document(request).placements
    doc.placements.remove(next(p for p in doc.placements if p.parameters.get('frame') == 0))
    doc.placements.remove(next(p for p in doc.placements if p.role == 'jamb_head'))
    assert {code: passed for code, passed, *_ in rule_checks(doc, None)} == {
        'radial_roof_frame': False, 'axial_portals': False}
