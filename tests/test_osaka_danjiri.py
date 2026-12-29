from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.osaka_danjiri import bogie, cradle, members
from core.architecture.timber_monuments import builder


def fit(parts):
    strap,bolster,*keys = parts
    def corner(mesh,x,y,z):
        assert np.linalg.norm(mesh.vertices-[x,y,z],axis=1).min()<1e-8
    for s,key in zip((-1,1),keys,strict=True):
        for t in (-1,1):
            x = t*.32
            for d in (.24,.52):
                corner(strap,x,.82,s*d)
                corner(bolster,x,.82,s*d)
                corner(bolster,x,.24,s*d)
            for d in (.30,.46):
                corner(strap,x,1.02+s*.1*x,s*d)
                corner(key,t*.72,.82,s*d)
                corner(key,t*.72,1.02+s*t*.072,s*d)


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_shift(part,axis):
    parts = [m for _,m in cradle()]
    fit(parts)
    parts[part].apply_translation(.08*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('index',[2,3])
def test_reversed_draw(index):
    parts = [m for _,m in cradle()]
    # Gross U + pierced bolster minus mortises + protruding key ends.
    gross = .64*(1.04*.28+2*.28*1.48)+.58*(.96*1.68-2*.64*.28)
    assert sum(m.volume for m in parts)==pytest.approx(gross+2*.8*.2*.16)
    v = parts[index].vertices
    high = v[:,1]>.9
    v[high,1] = 2.04-v[high,1]
    with pytest.raises(AssertionError):
        fit(parts)


def test_axle_seats():
    stock = list(bogie())
    axle = stock[0][1]
    for r,m in stock:
        if r=='strap':
            assert m.bounds[0,1]+.28==pytest.approx(axle.bounds[0,1])
            for z in axle.bounds[:,2]:
                assert np.any(np.isclose(m.vertices[:,2],z)&np.isclose(m.vertices[:,1],1.06))
        if r=='bolster':
            assert m.bounds[0,1]==pytest.approx(axle.bounds[1,1])
        if r=='hub':
            radius = np.linalg.norm(m.vertices[:,1:]-[1.3,0],axis=1).min()
            assert radius*np.cos(np.pi/48)>.24*np.sqrt(2)
        if r=='tyre':
            assert m.bounds[0,1]==pytest.approx(0)


def test_shipyard():
    assert builder('osaka_danjiri') is members
    c = Counter(r for r,_ in members())
    assert c['strap']==c['bolster']==c['tyre']==84 and c['drawkey']==168
    assert c['king']==91 and c['quay']==7 and c['board']==840 and c['paper']==546
