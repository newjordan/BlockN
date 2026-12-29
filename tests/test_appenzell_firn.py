from collections import Counter
from itertools import product
from math import tan
import numpy as np
import pytest
from core.architecture.appenzell_firn import voussoir, pitch, A
from core.architecture.timber_monuments import builder


def register(parts,f):
    for m,s in zip(parts,(1,-1,0),strict=True):
        for a,b,d in product((-1,1),(-1,1),([0,s] if s else [-1,0,1])):
            point = [a*(.39 if s else .48),b*(.17+abs(d)*f),-28+d*.4]
            assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = [m for _,m in voussoir()]
    parts[i].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        register(parts,.14)


@pytest.mark.parametrize('f',[.08,.14,.22])
def test_stock(f):
    parts = [m for _,m in voussoir(f)]
    register(parts,f)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = .78*1.7*56*tan(A/2)+.18*.8*(.34+f)
    assert sum(m.volume for m in parts)==pytest.approx(stock)


def test_mitres():
    for k in range(15):
        for (_,m),(_,n) in zip(voussoir(),voussoir()):
            if m.bounds[1,1]<1:
                continue
            end = m.vertices[:,1]>1
            start = n.vertices[:,1]<-1
            u = pitch(m,(k+.5)*A).vertices[end]
            v = pitch(n,(k+1.5)*A).vertices[start]
            assert len(u)==len(v)==6
            assert np.linalg.norm(u[:,None]-v,axis=2).min(1).max()<1e-8


def test_shell():
    c = Counter(role for role,m in builder('appenzell_firn')())
    assert c['heart']==c['sap']==c['butterfly']==656
    assert c['seat']==640 and c['tread']==360 and c['brass']==328
    assert sum(c[r] for r in ('ice','snow','frost','cream','red'))==15744+160
