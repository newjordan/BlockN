import pytest
from core.architecture import BuildRequest
from core.architecture.burgeltz import ward_route
from core.architecture.germancastles import EIFEL, build_document
from core.architecture.grammar import Bounds, paved_below


@pytest.fixture(scope='module')
def parts():
    return build_document(BuildRequest(product=EIFEL, detail='concept', seed=41)).placements


def test_ward_access(parts):
    boxes = [Bounds.of(p) for p in parts if p.role != 'crag' and p.position[2] < 0]
    for lane in ward_route():
        assert paved_below(lane, boxes), lane
        assert not [b for b in boxes if lane.intersects(b)], lane
    for n in (3.2, 6.2, 8.2, 13.4):
        barrier = Bounds((-5, 6, -n-.1), (-2, 12, -n+.1))
        assert any(lane.intersects(barrier) for lane in ward_route())
    assert {p.parameters['ward_gate'] for p in parts if 'ward_gate' in p.parameters
            and p.parameters.get('keystone')} == {'foot', 'chapel', 'landing', 'burghof'}


def test_stair_damage(parts):
    rows = {(p.parameters['ascent'], p.parameters['course_part']): Bounds.of(p)
            for p in parts if 'ascent' in p.parameters}

    def sound(blocks):
        return all((i, tag) in blocks and paved_below(blocks[i, tag], list(blocks.values()))
                   for i in range(16) for tag in ('bed', 'tread', 'east', 'west'))

    assert sound(rows)
    for tag in ('bed', 'tread', 'west'):
        damaged = rows.copy()
        b = damaged.pop((7, tag))
        assert not sound(damaged)
        damaged[7, tag] = Bounds((b.low[0]+3, *b.low[1:]), (b.high[0]+3, *b.high[1:]))
        assert not sound(damaged)
