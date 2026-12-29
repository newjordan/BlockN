from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.luzern_fasnacht import members, valley
from core.architecture.timber_monuments import builder


def fit(parts):
    fork,tongue,*bars = parts
    for s,bar in zip((-1,1),bars,strict=True):
        for m,widths in ((fork,(.2,.5)),(tongue,(.2,)),(bar,(.78,))):
            for w,t,d in product(widths,(-1,1),(.26,.5)):
                x = t*w
                for y in (-.12,.12+s*.12*x):
                    assert np.linalg.norm(m.vertices-[x,y,s*d],axis=1).min()<1e-8


def test_stock():
    parts = [m for _,m in valley(1)]
    fit(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(12*1.2+2*.56*.24**2)


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in valley(1)]
    parts[i].apply_translation(.02*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('i',(2,3))
def test_wrong_drive(i):
    parts = [m for _,m in valley(1)]
    parts[i].vertices[:,0] *= -1
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('travel',np.linspace(0,1.3,27))
def test_withdrawal(travel):
    for s,(_,bar) in zip((-1,1),list(valley(1))[2:],strict=True):
        x,y,z = bar.vertices.T
        roof = np.polyfit(x[y>0]+s*travel,y[y>0],1)
        for p in (-.5,.5):
            assert np.polyval(roof,p)==pytest.approx(.12+s*.12*p-.12*travel)
        assert y.min()==pytest.approx(-.12)


def test_guilds():
    assert builder('luzern_fasnacht') is members
    c = Counter(role for role,_ in members())
    assert c['fork']==c['tongue']==25 and c['drawbar']==90
    assert c['mast']==220 and c['tie']==55 and c['tread']==300
    assert c['rafter']==c['slate']+c['blue']==9600
