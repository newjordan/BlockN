from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bucovina_fan import lift, members, LEVELS
from core.architecture.timber_monuments import builder


def fit(parts,stage,draw):
    h = LEVELS[stage]
    for axis,d in ((0,-.24),(2,.24)):
        pin = parts[2+axis//2]
        box = np.array([[-.1,h+d-.1,-.1],[.1,h+d+.1,.1]])
        box[:,axis] = [-1.12+draw,1.12+draw]
        assert np.allclose(pin.bounds,box)
        for m,planes in zip(parts,((-.35,.35),(-.85,-.36,.36,.85))):
            for a,b,c in product(planes,*box.T[[1,2-axis]]):
                pt = [a,b,c] if axis==0 else [c,b,a]
                assert np.min(np.linalg.norm(m.vertices-pt,axis=1))<1e-8


@pytest.mark.parametrize('stage,draw', list(product(range(3),np.linspace(0,2,11))))
def test_lift(stage,draw):
    parts = [m for _,m in lift(stage,draw)]
    fit(parts,stage,draw)
    assert all(m.is_volume for m in parts)
    stock = .7**2*14.1+(1.7**2-.72**2)*1.2
    assert sum(m.volume for m in parts)==pytest.approx(stock+.04*(4.48-6*.7-2*.98))


@pytest.mark.parametrize('i,k', list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in lift()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,0,0)


def test_court():
    assert builder('bucovina_fan') is members
    c = Counter(role for role,_ in members())
    assert c['mast']==c['dog']==c['bolt']==c['collar']==c['queen']==102
    assert c['hip']==20 and c['jack']==430 and c['rafter']==1114
    assert c['kawara']>30000
