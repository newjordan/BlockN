"""Damage the actual road, stair and vaulted beds of the Saffron Funduq."""
from core.architecture import BuildRequest, build
from core.architecture.andalusi import Mosque, FORMS, rule_checks, _lo, _hi
from core.architecture.funduq import faults


def test_funduq():
    request = BuildRequest(product='andalusi-mosque', variant='maqsura', detail='concept',
                           parameters={'funduq': True})
    result = build(request)
    assert result.quality.status == 'pass'
    doc = result.document
    assert len(doc.placements) > 10000
    doc.metadata.clear()
    for tag in ('pack.-1.0.3', 'horse.1.8', 'round.-1.-12', 'road.1', 'rise', 'road'):
        i = next(i for i,p in enumerate(doc.placements) if p.parameters.get('part') == tag or
                 (p.parameters.get('opening_id') == tag and p.parameters.get('keystone')))
        member = doc.placements.pop(i)
        code, ok, *_ = next(rule_checks(doc, FORMS[request.product]))
        assert code == 'funduq' and not ok, tag
        doc.placements.insert(i, member)
    m = Mosque(request)
    m.plan()
    boxes = [(_lo(p),_hi(p)) for p in doc.placements]
    for x,y,v in [(0,1,-14), (-13,1,4), (5,3,-8), (-7,6,-3.5), (9,6,8), (12,6,-12)]:
        z = v-m.d/2-18
        block = ((x-.2,y,z-.2),(x+.2,y+.5,z+.2))
        assert any(faults(m, boxes+[block]))
