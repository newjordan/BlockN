from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sado_ondeko import members, saddle, drum
from core.architecture.timber_monuments import builder


def fit(parts):
    base,lid,*keys = parts
    for s,key in zip((-1,1),keys,strict=True):
        for m,r in ((base,.11),(key,.34)):
            for x,t in product((-r,r),(-.07,.07)):
                for y in (.54,.68+.3*x):
                    assert np.linalg.norm(m.vertices-[x,y,s*.65+t],axis=1).min()<1e-8
        for m in (lid,base):
            for x,t in product((-.11,.11),(-.15,.15)):
                assert np.linalg.norm(m.vertices-[x,0,s*.65+t],axis=1).min()<1e-8


def test_stock():
    parts = [m for _,m in saddle()]
    fit(parts)
    assert all(m.is_volume for m in parts)
    hole = 24*.31**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.56*(2*1.14-hole)+2*(.22*.3*.32+.46*.14**2))


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in saddle()]
    parts[i].apply_translation(.015*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts)


def test_reversed_tusk():
    parts = [m for _,m in saddle()]
    parts[2].vertices[:,0] *= -1
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('angle',np.linspace(-.35,.35,29))
def test_motion(angle):
    for role,m in drum(angle):
        x,y,z = m.vertices.T
        if role=='pivot':
            assert np.hypot(y,z).max()<.31*np.cos(np.pi/48)
            assert abs(x).min()<1.72 and abs(x).max()>2.28
        elif role not in ('saddle','lid','stand','tusk'):
            assert abs(x).max()<1.72 and y.min()>-2.6


def test_terraces():
    assert builder('sado_ondeko') is members
    c = Counter(role for role,_ in members())
    assert c['barrel']==63 and c['saddle']==c['pivot']==126 and c['tusk']==252
    assert c['mast']==112 and c['kawara']==8820 and c['tread']==285
