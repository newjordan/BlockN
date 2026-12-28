from dataclasses import replace

from core.architecture.pagoda import build_document
from core.architecture.precinct import gate_defects
from scripts.precinct_plates import REQUEST


def test_outer_gate_damage():
    doc = build_document(REQUEST)
    parts = [p for p in doc.placements if p.id.startswith('mon.')]

    def sound(members):
        return not list(gate_defects(members, -15.5))

    assert sound(parts)
    for role in ('pad','monpost','girt','capbeam','king','munagi','keta','common','pantile','path'):
        p = next(p for p in parts if p.id.startswith('mon.') and p.role == role)
        rest = [q for q in parts if q is not p]
        assert not sound(rest), role
        x,y,z = p.position
        assert not sound(rest+[replace(p,position=(x,y+.2,z))]), role
    assert not sound(parts+[replace(p,id='barrier',position=(-15.5,1,-17))])
