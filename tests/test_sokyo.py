from collections import Counter
import numpy as np
import pytest
from core.architecture.sokyo import crown, members, station


def fit(x, stock):
    key,stem,*leaves = stock
    for m in stock:
        assert m.is_volume
    for m in [stem,*leaves]:
        v = m.vertices
        bore = v[(abs(v[:,0])<.2)&(abs(v[:,1])<.3)]
        assert len(bore)==8
        for p in bore:
            a,b = key.bounds[:,2]
            assert a<p[2]<b
            ends = [key.vertices[key.vertices[:,2]==z,:2] for z in (a,b)]
            corners = ends[0]+(ends[1]-ends[0])*((p[2]-a)/(b-a))
            assert np.min(np.linalg.norm(corners-p[:2],axis=1))<1e-8
    assert np.isclose(stem.bounds[0,1]+crown(x),-2.79)
    for a,b in zip([leaves[0],leaves[1],stem,leaves[2]], [leaves[1],stem,leaves[2],leaves[3]]):
        assert np.isclose(a.bounds[1,2],b.bounds[0,2])


@pytest.mark.parametrize('x',range(-32,33,4))
def test_lamination(x):
    stock = [m for _,m in station(x)]
    fit(x,stock)
    if x<32:
        for a,(_,b) in zip(stock[2:],list(station(x+4))[2:]):
            def end(m,x,i):
                v = m.vertices
                return {tuple(p.round(7)) for p in v[v[:,0]==m.bounds[i,0]]+[x,crown(x),0]}
            assert end(a,x,1)==end(b,x+4,0)


@pytest.mark.parametrize('i',range(6))
def test_shear_damage(i):
    stock = [m for _,m in station(12)]
    stock[i].apply_translation([0,.018,0])
    with pytest.raises(AssertionError):
        fit(12,stock)


def test_suspension():
    counts = Counter()
    seats = []
    for role,m in members():
        counts[role]+=1
        if role=='footpin':
            seats.append(m.bounds[1,1])
        if role=='transom':
            assert np.isclose(m.bounds[0,1],seats[-1])
    assert counts['transom']==counts['sling']==counts['drawkey']==34
    assert counts['outer']==counts['inner']==68
    assert counts['hoju']==2 and counts['sutra']==1728
