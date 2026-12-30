from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.luzern_zinken import rib, span
from core.architecture.timber_monuments import builder


def check(parts):
    left,up,down,right = parts
    for sign,key in ((-1,up),(1,down)):
        for y,z,side in product(np.linspace(-1,1,6)[1:-1],(-.21,.21),(-1,1)):
            x = sign*.34+side*(.15+sign*.035*y)
            p = [x,y-.75,z-4]
            for m in (key,left,right):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in rib(-2)][18:22]
    check(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts)


@pytest.mark.parametrize('draft',[.01,.035,.07])
def test_stock(draft):
    parts = [m for _,m in rib(2,draft)]
    assert all(m.body_count==1 and m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(56*2*.9+26*.3*.64*.42)


def test_seats():
    stock = list(span())
    for role,m in stock:
        if role=='spandrel':
            assert m.is_volume and m.bounds[1,1]==pytest.approx(.68)
        if role in ('frontkey','backkey'):
            assert m.bounds[1,1]<.68
        if role in ('heart','spruce'):
            assert m.bounds[0,1]>=-15.75
    c = Counter(role for role,_ in builder('luzern_zinken')())
    assert c['frontkey']==c['backkey']==195
    assert c['heart']==c['spruce']==105
    assert c['spandrel']==210 and c['joist']==336
    assert c['red']+c['azure']==43*32
