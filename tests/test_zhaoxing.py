from collections import Counter
import numpy as np
import pytest
from core.architecture.zhaoxing import loom
from core.architecture.timber_monuments import builder


def fit(parts):
    points = [set(map(tuple,m.vertices.round(6))) for _,m in parts]
    for i in range(4):
        for j in range((len(parts)-4)//4):
            mast,rail,pin = points[i],points[4+j*4+i%2],points[6+j*4+i//2]
            assert len(mast & rail)==16 and len(rail & pin)==8
            assert len(mast & pin)==16


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(8))
def test_damage(axis,part):
    parts = list(loom(1))
    fit(parts)
    parts[part][1].apply_translation(.07*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


@pytest.mark.parametrize('n',[7,11])
def test_pierced_stock(n):
    parts = list(loom(n))
    fit(parts)
    assert all(m.is_volume for _,m in parts)
    stock = 4*.92**2*(8+3*(n-1))+4*n*(4-.92)*(.54*.8+.28*.34)
    assert sum(m.volume for _,m in parts)==pytest.approx(stock)


def test_courts():
    c = Counter(r for r,_ in builder('zhaoxing')())
    assert c['column']==12 and c['rail']==c['shuttle']==50
    assert c['ring']==200 and c['bench']==24 and c['stave']==1152
    assert c['kawara']>20000
