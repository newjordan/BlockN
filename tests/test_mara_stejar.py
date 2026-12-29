from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.mara_stejar import course, tower
from core.architecture.timber_monuments import builder


def seats(parts):
    for a,b in product(range(2),repeat=2):
        for d,w in [(4.2,.2),(5,.32)]:
            for y,s in product((.2,.65),(-1,1)):
                target = [(2*b-1)*4.6+s*w,y,(2*a-1)*d]
                for m in (parts[2*a],parts[2*b+1]):
                    assert np.linalg.norm(m.vertices-target,axis=1).min()<1e-9


@pytest.mark.parametrize('i,axis',list(product(range(4),range(3))))
def test_damage(i,axis):
    parts = [m for _,m in course()]
    parts[i].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seats(parts)


def test_stopped_tails():
    parts = [m for _,m in course()]
    seats(parts)
    for rail,tail in zip(parts[::2],parts[1::2]):
        cut = 2*.52*.8*.45
        assert rail.volume==pytest.approx(10.5*.8*.65-cut)
        assert tail.volume==pytest.approx(8.4*.8*.65+cut)
    assert all(m.is_volume and m.body_count==1 for m in parts)


def test_stagger():
    stock = tower(40)
    next(stock)
    for j in range(40):
        for i in range(4):
            r,m = next(stock)
            assert m.bounds[:,1]==pytest.approx([j*.65,(j+1)*.65])
            assert m.extents[2*(j%2)]==pytest.approx(10.5 if r=='liprail' else .8)
    assert next(stock)[1].bounds[0,1]==pytest.approx(26)


def test_precinct():
    c = Counter(r for r,m in builder('mara_stejar')())
    assert c['liprail']==c['tail']==168
    assert c['yoke']==3 and c['bench']==32
    assert c['kawara']+c['slate']+c['copper']==26016
