import pytest

from core.architecture import BuildRequest, build
from core.architecture.germancastles import BAVARIA, EIFEL, SWABIA


@pytest.mark.parametrize('product,turrets,signature', [
    (BAVARIA, 3, 'gate'), (EIFEL, 5, 'framing'), (SWABIA, 11, 'curtain'),
])
def test_castle_studies(product, turrets, signature):
    result = build(BuildRequest(product=product, seed=41, parameters={'roofline': 'dormered-ridge'}))
    assert result.quality.status == 'pass'
    parts = result.document.placements
    assert any(p.role == 'casement' and p.substance == 'oak' for p in parts)
    assert any(p.role == 'light' and p.parameters.get('casement_id') for p in parts)
    assert any(c.code == 'germancastles.window_fit' and c.status == 'pass' for c in result.quality.checks)
    assert sum(p.role == 'pinnacle' for p in parts) >= turrets
    assert any(p.role == signature for p in parts)

    if product == BAVARIA:
        # The stair towers flank the bent Palas; the square watchtower is across
        # the ward, not a third corner turret on the same building.
        tips = sorted((p.position[1]+p.dimensions[1]/2, p.position[0], p.position[2])
                      for p in parts if p.role == 'pinnacle')
        core = [next(t for t in tips if abs(t[0] - h) < 0.2) for h in (62.8, 71.0, 90.0)]
        assert core[0][1] > 30 and core[1][1] < -40 and core[2][1] < -40
        assert core[1][2] > 0 > core[2][2]
        assert max(p.position[0] for p in parts if p.role=='gate') > 55


def test_eltz_south_footings():
    from core.architecture.burgeltz import south_bearing
    from core.architecture.germancastles import build_document
    from core.architecture.grammar import Bounds, paved_below

    parts = build_document(BuildRequest(product=EIFEL, detail='concept', seed=41)).placements
    assert south_bearing(parts)
    for key, left, right, front, seat in [('platt', -14.8, -6.2, 18.8, 6.2),
                                          ('kempenich', -1.6, 8.6, 18.6, 6.2),
                                          ('bastion', -14.6, 9.6, 21.2, 4.3)]:
        row = [p for p in parts if p.parameters.get('south_foot') == key]
        assert paved_below(Bounds((left, seat, front-.45), (right, seat+1, front)),
                           [Bounds.of(p) for p in row])
        bottom = min(row, key=lambda p: Bounds.of(p).low[1])
        assert not south_bearing([p for p in parts if p is not bottom])
    for tier in (0, 1):
        assert not south_bearing([p for p in parts if p.parameters.get('south_ledge') != tier])


def test_eltz_carriageway():
    from core.architecture.burgeltz import carriage_route
    from core.architecture.germancastles import build_document
    from core.architecture.grammar import Bounds, paved_below

    parts = build_document(BuildRequest(product=EIFEL, detail='concept', seed=41)).placements
    keys = [p for p in parts if p.parameters.get('keystone') and 'carriage' in p.parameters]
    assert {p.parameters['carriage'] for p in keys} == {'court', 'bridge'}
    # The irregular rock cap is checked triangle by triangle on GLB reload.
    boxes = [Bounds.of(p) for p in parts if p.role != 'crag' and p.position[2] < -12]

    def passable(solids):
        return all(paved_below(lane, solids) and not any(lane.intersects(b) for b in solids)
                   for lane in carriage_route())

    assert passable(boxes)
    for tag in ('causeway', 'bridge_step'):
        lost = next(Bounds.of(p) for p in parts if p.parameters.get(tag) == 1)
        assert not passable([b for b in boxes if b != lost])
    for n in (15.2, 20.4, 21.2):
        assert not passable(boxes + [Bounds((-10, 6, -n-.1), (-7.6, 9, -n+.1))])
