from collections import Counter
import numpy as np
import pytest
from core.architecture.padang_sawah import scissors, ridge
from core.architecture.timber_monuments import builder


def fit(parts):
    a,b,p,q = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    assert len(a & b)==60
    for peg in (p,q):
        assert len(a & peg)==len(b & peg)==8
        assert len(a & b & peg)==4


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',range(4))
def test_displaced(axis,piece):
    parts = list(scissors())
    fit(parts)
    parts[piece][1].apply_translation(np.eye(3)[axis]*.06)
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('pin',[.035,.055,.075])
def test_stock(pin):
    parts = list(scissors(pin))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    # Two full rakes minus one shared diamond plus four projecting ends.
    assert sum(m.volume for _,m in parts)==pytest.approx(
        2*6.6*.96*.76-2*.48**2*.76+4*.24*2*(2*pin)**2)
    for _,m in parts[:2]:
        for y in (-5,1.6):
            seat = m.vertices[m.vertices[:,1]==y]
            assert np.ptp(seat[:,2])==pytest.approx(.96)


def test_harvest():
    c = Counter()
    for r,m in builder('padang_sawah')():
        c[r]+=1
        if r=='king' and m.bounds[0,1]>20:
            x,y,_ = m.vertices[m.vertices[:,1]>23].T
            u = x.round()
            assert np.allclose(y+.32,ridge(u)+.32*(ridge(u+.5*np.sign(x-u))-ridge(u)))
    assert c['sun']==c['rain']==c['bridge']==17 and c['drift']==34
    assert c['tip']==21 and c['fork']==174
    assert c['ijuk']+c['fibre']+c['charcoal']==(144+8*22)*36
