from collections import Counter
import numpy as np
import pytest
from core.architecture.otaki import lock, transfer, grade, track
from core.architecture.timber_monuments import builder


def fits(parts):
    for m,(a,b) in zip(parts, [(-.36,-.12),(-.12,.12),(.12,.36),(-.58,.58)]):
        x,y,z = m.vertices.T
        ring = abs(y)<.15
        if not (ring.sum()==8 and np.allclose(abs(x[ring]),.1) and
                np.allclose(abs(y[ring]),.08-.032*z[ring]) and
                np.allclose([z.min(),z.max()],[a,b])):
            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in lock()]
    assert fits(parts)
    parts[index].apply_translation(.015*axis)
    assert not fits(parts)


def test_double_shear():
    parts = [m for _,m in lock()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)-.2*.16*.44==pytest.approx(4.6*.72**2)
    for shift in np.linspace(0,.94,48):
        z = np.linspace(-.36,min(.36,.58-shift),30)
        assert np.all(.08-.032*(z+shift)<=.08-.032*z+1e-12)


def test_tables():
    for s,i in [(1,0),(-1,1)]:
        for travel in np.linspace(0,9,19):
            table = list(transfer(s,travel))
            heads = [m for r,m in table if r=='steel' and m.bounds[1,1]>grade(i,s*48)+.82]
            z = 9-9*i-travel
            assert len(heads)==8
            for m in heads:
                assert abs(m.bounds.mean(0)[2]-z)==pytest.approx(.431)
                assert m.bounds[1,1]==pytest.approx(grade(i+1,s*48)+.84)
            for r,m in table:
                if r=='runner':
                    assert abs(m.bounds.mean(0)[2]-4.5*s)+.46<8
        for j in (i,i+1):
            for r,m in track((-1)**j/16):
                if r=='steel':
                    x,y,w = m.vertices.T
                    assert np.isclose(abs(w).min(),.381) or max(y-x*(-1)**j/16)<=.8+1e-9


def test_gorge():
    n = Counter(r for r,_ in builder('otaki')())
    assert n['pile']==n['wedge']==n['blade']==150 and n['flitch']==300
    assert n['board']==3840 and n['sleeper']==640 and n['spike']==2560
    assert n['runner']==20 and n['way']==10
