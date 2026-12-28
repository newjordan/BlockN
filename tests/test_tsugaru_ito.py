from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tsugaru_ito import bridge, arc
from core.architecture.timber_monuments import builder


def seated(parts,stop):
    table,koma,pin = parts
    def has(m,x,y,z):
        return np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1))
    for c,s,t,y in product((-.8,.8),(-1,1),(-1,1),(.16,.24,.32,.48)):
        x = c+s*(.14+.21*(.48-y))
        if not has(koma,x,y,.8*stop+t*.22) or not has(table,x,y,t*1.5):
            return False
        if y in (.24,.32):
            z = .8*stop+t*.04
            if not (has(koma,x,y,z) and has(table,x,y,z) and has(pin,s*1.64,y,z)):
                return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('delta',.02*np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(part,delta):
    parts = [m for _,m in bridge()]
    assert seated(parts,0)
    parts[part].apply_translation(delta)
    assert not seated(parts,0)


@pytest.mark.parametrize('stop',[-1,0,1])
def test_station(stop):
    parts = [m for _,m in bridge(stop)]
    assert seated(parts,stop) and all(m.is_volume for m in parts)
    width = .14*2+.21*.32
    expected = 2.8*(3*.48+.44*.36)-2*width*.32*(3-.44)
    bore_width = .28+.42*(.48-.28)
    expected += (.48-2*(2.8-2*bore_width))*.08**2
    assert np.isclose(sum(m.volume for m in parts),expected)


def test_shells():
    for i in range(95):
        a,b = [arc(38.4,39,j,0,.4) for j in (i,i+1)]
        assert len(set(map(tuple,a.vertices)) & set(map(tuple,b.vertices)))==4
    counts = Counter(r for r,m in builder('tsugaru_ito')())
    assert counts['rib']==2592 and counts['bench']==3360
    assert counts['koma']==11 and counts['ito']==99 and counts['kawara']==28944
