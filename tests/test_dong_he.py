from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.dong_he import basket, LENGTHS, LANES
from core.architecture.timber_monuments import builder


def fit(parts,flare):
    for i,r in enumerate(LENGTHS[:-1]):
        for side in (-1,1):
            key = parts[i*7+5+int(side>0)]
            for level,d in product((-1,0,1),(-1,1)):
                x = side*(r-1)+d*(.18+flare*abs(level))
                y = 1.2*(i+1)+level*.3
                def edge(m,z):
                    for t in (-1,1):
                        assert np.linalg.norm(m.vertices-[x,y,z[0]+t*z[1]],axis=1).min()<1e-8
                edge(key,(0,4.8))
                for j,z in enumerate(LANES):
                    for k in (0,1):
                        if not level or level==2*k-1:
                            edge(parts[7*(i+k)+j],(z,.42))


@pytest.mark.parametrize('index,axis',list(product(range(40),range(3))))
def test_displaced(index,axis):
    parts = [m for _,m in basket()]
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.15)


@pytest.mark.parametrize('flare',[.05,.15,.22])
def test_basket(flare):
    parts = [m for _,m in basket(flare)]
    fit(parts,flare)
    assert all(m.body_count==1 and m.is_volume for m in parts)
    stock = sum(LENGTHS)*2*1.2*.84*5
    assert sum(m.volume for m in parts)==pytest.approx(stock+10*.6*(.36+flare)*(9.6-5*.84))


def test_confluence():
    c = Counter(role for role,m in builder('dong_he')())
    assert c['butterfly']==90 and c['girder']==45
    assert c['deck']==720 and c['hide']==384
