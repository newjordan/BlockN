from collections import Counter
import numpy as np
import pytest
from core.architecture.posavina import corner
from core.architecture.timber_monuments import builder


def fit(a,b):
    assert len(set(map(tuple,a.vertices)) & set(map(tuple,b.vertices)))==40


@pytest.mark.parametrize('reverse',[False,True])
@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('piece',[0,1])
def test_damage(reverse,axis,piece):
    pair = [m for _,m in corner(reverse)]
    fit(*pair)
    pair[piece].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*pair)


@pytest.mark.parametrize('reverse',[False,True])
def test_lap(reverse):
    a,b = [m for _,m in corner(reverse)]
    assert a.is_volume and b.is_volume
    assert a.volume+b.volume==pytest.approx((2*5.9-.6)*.6*.4)
    assert a.extents[2 if reverse else 0]==pytest.approx(5.9)


def test_courts():
    counts = Counter()
    hooks = []
    for role,m in builder('posavina')():
        counts[role]+=1
        if role=='hook':
            hooks.append(m.bounds[:,1])
    assert counts['hook']==counts['socket']==704
    assert counts['spire']==4 and counts['rafter']==272
    assert counts['board']==1336 and counts['kawara']>30000
    courses = np.array(hooks).reshape(64,11,2)
    np.testing.assert_allclose(courses[:,1:,0],courses[:,:-1,1])
