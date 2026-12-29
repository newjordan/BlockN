from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.iwakuni_kagetsu import lamina, members
from core.architecture.timber_monuments import builder


def fit(stock,j,r):
    for i,key in enumerate(stock[1::2]):
        x = -19+2*j+10*i
        for side,shoe in zip((-1,1),stock[2*i::2]):
            for dx,h in [(0,.14),(0,.26),(.38,.065),(.38,.335)]:
                u = x+side*dx
                y = .4*j+h+r*(1-(x*x+1+2*x*side*dx)/400)
                for m,d in [(shoe,.28),(key,.36)]:
                    for z in (-d,d):
                        assert np.linalg.norm(m.vertices-[u,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part,axis',list(product(range(9),range(3))))
def test_displacement(part,axis):
    stock = [m for _,m in lamina(2,7)]
    fit(stock,2,7)
    stock[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(stock,2,7)


def test_courses():
    for r in (3,5,7):
        centers = []
        for j in range(5):
            stock = [m for _,m in lamina(j,r)]
            fit(stock,j,r)
            centers.extend(m.bounds[:,0].mean() for m in stock[1::2])
            assert sum(m.volume/(.72 if i%2 else .56) for i,m in enumerate(stock))==pytest.approx(16)
        assert sorted(centers)==pytest.approx(list(range(-19,20,2)))
    v = stock[1].vertices
    v[v[:,0]==v[:,0].max(),0] -= .1
    with pytest.raises(AssertionError):
        fit(stock,4,7)


def test_promenade():
    assert builder('iwakuni_kagetsu') is members
    c = Counter(role for role,m in members())
    assert c['seat']==10 and c['gold']==12
    assert c['shoe']==825 and c['heel']==550 and c['butterfly']==1100
    assert c['transom']==200 and c['board']==1856
