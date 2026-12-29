from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.aotearoa_whetu import cradle, waka
from core.architecture.timber_monuments import builder


def fit(parts,t):
    for i,z in enumerate((-.26,.26)):
        for s,d in product((-1,1),repeat=2):
            for k,x,y in ((0,.78,13-t/2),(1,.51,14+t/2),(2+i,.78,14+t/2),(2+i,.78,13-t/2)):
                for a in (-1,1):
                    delta = parts[k][1].vertices-[s*x,y+a*t/2,z+d*t/2]
                    assert np.linalg.norm(delta,axis=1).min()<1e-8


@pytest.mark.parametrize('t',[.08,.12,.16])
def test_binding(t):
    parts = list(cradle(t))
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    wood = (1.56*13.54-1.02*.44)*1.1+1.02*1.2*4-2*t*t*(1.56+1.02)
    bindings = 2*t*((1.56+2*t)*(1+2*t)-1.56)
    assert sum(m.volume for _,m in parts)==pytest.approx(wood+bindings)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(cradle())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.12)


def test_sheer_and_seats():
    parts = list(waka())
    thwarts = [m.bounds for r,m in parts if r=='thwart']
    beds = [m.bounds for r,m in parts if r=='bed']
    assert thwarts[8][1,0]>thwarts[0][1,0]*2
    for seat,bed in zip(thwarts,beds):
        assert seat[0,1]-bed[1,1]==pytest.approx(2.17)
        assert seat[0,1]==pytest.approx(2.47+2*((seat[:,2].mean()-39)/17)**2)


def test_school():
    c = Counter(r for r,m in builder('aotearoa_whetu')())
    assert c['spine']==c['totara']==44 and c['flax']==88
    assert c['rib']==8*24*17 and c['cord']==272 and c['thwart']==136
    assert c['star']==c['marker']==32 and c['plate']==8
