from collections import Counter
from math import pi, cos
import numpy as np
import pytest
from core.architecture.siljan import headstock, swing
from core.architecture.timber_monuments import builder


def fit(parts):
    beam = parts[0][1]
    assert np.allclose(beam.bounds,[[-4.6,-.6,-.55],[4.6,.6,.55]])
    assert beam.volume == pytest.approx(9.2*1.2*1.1-2*.6*.48*1.2)
    for s,i in [(-1,1),(1,4)]:
        hanger,key,pivot = [m for _,m in parts[i:i+3]]
        assert np.allclose(pivot.centroid,[5.35*s,0,0])
        assert np.allclose(hanger.bounds,[[s*.8-.3,-1.4,-.24],[s*.8+.3,1.2,.24]])
        assert hanger.volume == pytest.approx(.6*.48*2.6-.28*.3*.48)
        for x,y,z in key.vertices:
            assert abs(x-s*.8)==pytest.approx(.14)
            assert abs(z)==pytest.approx(.86)
            assert min(abs(y-.6),abs(y-.9-s*z*.15))<1e-9
            for t in [-.24,.24]:
                target = [x,.6 if y<.7 else .9+s*t*.15,t]
                assert np.min(np.linalg.norm(hanger.vertices-target,axis=1))<1e-9


@pytest.mark.parametrize('index',range(7))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = list(headstock())
    fit(parts)
    parts[index][1].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_swing():
    for a in np.linspace(-.6,.6,61):
        for role,m in swing(a):
            if role=='pivot':
                assert np.max(np.linalg.norm(m.vertices[:,1:],axis=1)) < .41*cos(pi/48)
            if role in ('bronze','tongue'):
                assert m.bounds[0,1]>-6.7 and m.bounds[1,1]<2.5
                assert np.max(np.linalg.norm(m.vertices[:,::2],axis=1))<6.6*cos(pi/8)


def test_palace():
    c = Counter(r for r,_ in builder('siljan')())
    assert c['mast']==56 and c['bronze']==7 and c['journal']==c['cotter']==14
    assert c['shingle']==39200 and c['kusabi']==120 and c['hashira']==60
