from collections import Counter
import numpy as np
import pytest
from core.architecture.akita_yuki import members, node, scissor
from core.architecture.timber_monuments import builder


def fit(parts):
    lower,upper,pin = parts
    for p in pin.vertices:
        if -.32<=p[1]<=0:
            assert np.linalg.norm(lower.vertices-p,axis=1).min()<1e-8
        if 0<=p[1]<=.32:
            assert np.linalg.norm(upper.vertices-p,axis=1).min()<1e-8
    for x in (-.15,.15):
        for z in (-.15,.15):
            for m in (lower,upper):
                assert np.linalg.norm(m.vertices-[x,0,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_shift(part,axis):
    parts = [m for _,m in scissor()]
    fit(parts)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock_and_pitches():
    stock = list(scissor())
    volume = (2*1.5*.3-.3**2)*.64+.1**2*.28
    assert sum(m.volume for _,m in stock)==pytest.approx(volume)
    for i in range(-6,6):
        x = i*1.5
        a = list(node(stock,x,0,22))
        assert sum(m.volume for _,m in a)==pytest.approx(volume*2)
        for k,d in enumerate((-1,1)):
            b = list(node(stock,x+1.5,d*1.5,22))
            end = a[k][1].vertices
            face = end[end[:,0]>x+.5]
            assert len(face)==12
            for p in face:
                assert np.linalg.norm(b[k][1].vertices-p,axis=1).min()<1e-8


def test_arena():
    assert builder('akita_yuki') is members
    c = Counter(role for role,m in members())
    assert c['lower']==c['upper']==c['drift']==1096
    assert c['ishi']==c['hashira']==176
    assert c['snow']+c['seam']==20480
