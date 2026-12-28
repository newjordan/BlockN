from core.architecture import BuildRequest
from core.architecture.andalusi import Mosque, maqsura_clear, rule_checks, _lo, _hi


def test_octagram():
    m = Mosque(BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                            width=48, height=48, depth=64, bays=15, levels=9))
    d = m.compose()
    boxes = [(_lo(p),_hi(p)) for p in d.placements]
    assert len(boxes)>10000 and maqsura_clear(m, boxes)
    for name, ok, *_ in rule_checks(d,m.form):
        assert ok, name
    z = m.zc[-2]+m.bay/2
    for i in (6,7,8):
        x = sum(m.edges[i:i+2])/2
        assert not maqsura_clear(m, boxes+[[[x-.1,m.deck-.1,z-.1],[x+.1,m.deck,z+.1]]])
    d.placements.remove(next(p for p in d.placements if p.role=='dome_rib' and p.parameters['course']==6))
    assert 'maqsura_domes' in [name for name,ok,*_ in rule_checks(d,m.form) if not ok]
