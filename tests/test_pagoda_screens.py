from dataclasses import replace
import pytest
from core.architecture.pagoda import build_document
from core.architecture.precinct import defects
from scripts.precinct_plates import REQUEST


@pytest.mark.parametrize('setting', ['open','left','right','closed'])
def test_screen_bypass(setting):
    parts = build_document(replace(REQUEST, parameters={'precinct':True,'screens':setting})).placements
    assert not list(defects(parts,-15.5,setting=setting))
    leaves = [p for p in parts if p.role == 'washi']
    assert len(leaves) == 4
    assert sum(abs(p.position[0]+15.5)<1 for p in leaves) == {'open':0,'closed':2}.get(setting,1)
    for p in leaves:
        z = p.position[2]-.018
        beads = [q for q in parts if q.role == 'guide' and abs(q.position[2]-z)<.07]
        assert len(beads) == 4
        assert all(abs(q.position[2]-z)-q.dimensions[2]/2 == pytest.approx(.034) for q in beads)


def test_screen_damage():
    parts = build_document(REQUEST).placements
    for role in ('guide','shikii','kamoi','stile','sash','washi','latticebar'):
        p = next(q for q in parts if q.role == role)
        rest = [q for q in parts if q is not p]
        assert role+' screen fit' in list(defects(rest,-15.5))
        x,y,z = p.position
        assert role+' screen fit' in list(defects(rest+[replace(p,position=(x,y,z+.10))],-15.5))
