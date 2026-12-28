from dataclasses import replace

from core.architecture.pagoda import build_document, rule_checks
from scripts.belfry_plates import REQUEST


def test_belfry_damage():
    doc = build_document(REQUEST)
    bell = [p for p in doc.placements if p.id.startswith('bell.')]
    rest = [p for p in doc.placements if not p.id.startswith('bell.')]

    def valid(parts):
        checks = rule_checks(replace(doc,placements=rest+parts),None)
        return next(ok for name,ok,*_ in checks if name=='precinct')

    assert valid(bell)
    for i,p in enumerate(bell):
        if p.role in ('common','bellroof'):
            continue
        assert not valid(bell[:i]+bell[i+1:]), p.id
        x,y,z = p.position
        moved = replace(p,position=(x,y+.4,z))
        assert not valid(bell[:i]+[moved]+bell[i+1:]), p.id
