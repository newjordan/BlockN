from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.tokushima_awa import bracket, members, fold
from core.architecture.timber_monuments import builder


def check(parts,angle):
    for m,xs in zip(parts,[(-.15,-.065),(.065,.15),(-.065,.065)]):
        for x,y,z in product(xs,(-.04,.04),(.17,.23)):
            v = fold(angle)[:3,:3] @ [x,y,z]
            assert np.linalg.norm(m.vertices-v,axis=1).min()<1e-9
    assert np.allclose(parts[3].bounds,[[-.19,-.036,-.036],[.19,.036,.036]])
    assert np.allclose(parts[4].vertices@fold(angle)[:3,:3],
                       list(bracket())[4][1].vertices)


@pytest.mark.parametrize('angle',[0,np.pi/2])
def test_stock(angle):
    p = [m for _,m in bracket(angle)]
    check(p,angle)
    assert all(m.is_volume for m in p)
    bore = 2*np.sqrt(2)*.04**2
    assert sum(m.volume for m in p[:3])==pytest.approx(
        .17*(.66*.375-bore-2*.08*.06)+.13*(.17*.905-bore-.08*.06))


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    p = [m for _,m in bracket()]
    p[i].apply_translation(.012*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(p,0)


@pytest.mark.parametrize('angle',np.linspace(.01,1.56,27))
def test_turned(angle):
    with pytest.raises(ValueError):
        list(bracket(angle))
    _,_,arm,pin = [m for _,m in bracket(angle,False)]
    assert np.allclose(arm.bounds[:,0],[-.065,.065])
    assert np.linalg.norm(pin.vertices[:,1:],axis=1).max()<.04*np.cos(np.pi/8)
    assert np.linalg.norm(arm.vertices[:,1:],axis=1).min()==pytest.approx(.04)


def test_tribunes():
    assert builder('tokushima_awa') is members
    c = Counter(r for r,_ in members())
    assert c['pivot']==c['arm']==c['kusabi']==1176
    assert c['seat']==1764 and c['hashira']==70 and c['post']==490
    assert c['kawara']==7*2*(61+59)*11
