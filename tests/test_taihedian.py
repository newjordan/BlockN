from dataclasses import replace
import numpy as np
import pytest
from core.architecture import taihedian as t, chinese
from core.architecture.timber_monuments import builder


@pytest.fixture(scope='module')
def hall():
    return chinese.build_document(t.request())


def test_eleven_bays(hall):
    assert builder('taihedian') is t.members
    cols = [p.position for p in hall.placements if p.role=='column']
    assert len({x for x,y,z in cols if z==min(c[2] for c in cols)})==12
    assert sum(p.role=='inner_column' for p in hall.placements)==20


def test_lost_crossing(hall):
    def sound(d):
        return next(ok for name,ok,*_ in chinese.rule_checks(d,chinese.FORMS[d.request.product]) if name=='dougong_laps')
    p = next(p for p in hall.placements if 'lap' in p.parameters)
    assert sound(hall) and not sound(replace(hall,placements=[q for q in hall.placements if q is not p]))


def test_mitres():
    rings = [m for role,m in t.zaojing(3.36,3.05) if role=='well']
    def closed(parts):
        _,counts = np.unique(np.vstack([m.vertices for m in parts]).round(6),axis=0,return_counts=True)
        return np.all(counts==2)
    assert len(rings)==56 and closed(rings) and not closed(rings[1:])


def test_stair_flights():
    steps = [m.bounds for role,m in t.podium() if role=='step' and m.bounds[1,2]<-23 and m.bounds[0,0]<3<m.bounds[1,0]]
    def walk(parts):
        a = np.array(sorted(parts,key=lambda b:b[1,1]))
        return np.allclose(np.diff(a[:,1,1]),.16) and np.allclose(np.delete(np.diff(a[:,1,2]),9),.32)
    assert len(steps)==20 and walk(steps) and not walk(steps[:4]+steps[5:])
