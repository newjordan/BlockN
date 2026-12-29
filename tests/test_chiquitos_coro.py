from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.chiquitos_coro import hammer, column, choir
from core.architecture.timber_monuments import builder


def fit(parts,draft):
    for i,(_,m) in enumerate(parts):
        for x,z in product((-.11,.11),(-1,1)):
            z *= (.4,.19,.7,.7)[i]
            ys = (.24,.56) if i<2 else ((.24,.56)[i-2],.4+draft*z)
            for y in ys:
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for i in (0,1):
        for p in product((-.24,.24),(.24,.56,.8),(-.19,.19)):
            assert np.linalg.norm(parts[i][1].vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('draft',[.06,.12,.18])
def test_stock(draft):
    parts = list(hammer(draft))
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(4.6*.8*.8+.2*.48*.38+1.2*.68*.8+.6*.22*.32)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_shift(i,d):
    parts = list(hammer())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_spiral():
    stock = [m for r,m in column(0,0,12) if r in ('cedar','umber')]
    for a,b in zip(stock,stock[1:]+stock[:1]):
        assert a.is_volume
        assert sum(np.linalg.norm(b.vertices-p,axis=1).min()<1e-8 for p in a.vertices)==98


def test_access():
    steps = [m.bounds for r,m in choir() if r=='tread']
    for flight in np.reshape(steps,(2,32,2,3)):
        assert np.allclose(flight[:,1,1],np.arange(1,33)*6/32)
        assert np.allclose(flight[:-1,1,2],flight[1:,0,2])
        assert flight[-1,1,2]==19.75


def test_mission():
    c = Counter(r for r,m in builder('chiquitos_coro')())
    assert c['hammer']==c['punch']==c['slip']==c['lock']==68
    assert c['foot']==80 and c['pipe']==61 and c['rafter']==34
    assert c['tile']+c['clay']==14688
