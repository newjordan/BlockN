from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.luzern_klang import saddle, members, shell, crest
from core.architecture.timber_monuments import builder


def contact(m,p):
    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


def fit(parts):
    shoe,cap,left,right,a,b = parts
    for x,z in product((-.38,.38),(-.21,.21)):
        for y in (-.18,0,.18):
            for m in (left,right):
                contact(m,[x,y,z])
    for peg,x,bar in ((a,-.84,left),(b,.84,right)):
        for dx,z,s in product((-.1,.1),(-.1,.1),(-1,1)):
            for m in (bar,shoe if s<0 else cap):
                contact(m,[x+dx,s*.36,z])
            contact(peg,[x+dx,s*.84,z])


@pytest.mark.parametrize('part,axis',list(product(range(6),range(3))))
def test_damage(part,axis):
    parts = [m for _,m in saddle()]
    fit(parts)
    parts[part].apply_translation(.07*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_missing_hook():
    parts = [m for _,m in saddle()]
    assert sum(m.volume for m in parts)==pytest.approx(2.6*1.44*1.04+1.4*.72*.42+2*.04*.24)
    v = parts[2].vertices
    v[v[:,0]>0,0] = 0
    with pytest.raises(AssertionError):
        fit(parts)


def test_ridge():
    bars = [m for r,m in shell(29) if r=='east']
    assert len(bars)==21
    for j,m in enumerate(bars,-10):
        assert m.bounds[1,0]==2
        assert m.bounds.mean(0)[1:]==pytest.approx([crest(29,j),2*j])


def test_palace():
    assert builder('luzern_klang') is members
    c = Counter(r for r,_ in members())
    assert c['shoe']==c['cap']==c['west']==c['east']==105
    assert c['peg']==210 and c['seat']==3500 and c['pipe']==405
    assert c['rib']==2520 and c['glass']==4000
