from collections import Counter
import numpy as np
import pytest
from core.architecture.narita import suspension
from core.architecture.timber_monuments import builder


def registered(parts):
    def has(m,p):
        return np.isclose(m.vertices,p).all(1).any()
    beam,left,k1,right,k2 = parts
    for x,h,key in [(-2.05,left,k1),(2.05,right,k2)]:
        for s in (-1,1):
            for z in (-.22,.22):
                for y in (6,6.7):
                    if not all(has(m,[x+s*.14,y,z]) for m in (beam,h)):
                        return False
                for y in (6.7,6.91+.12*z):
                    if not has(h,[x+s*.09,y,z]):
                        return False
            for z in (-.61,.61):
                for y in (6.7,6.91+.12*z):
                    if not has(key,[x+s*.09,y,z]):
                        return False
    return True


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(5))
def test_damage(axis,index):
    parts = [m for _,m in suspension()]
    assert registered(parts) and all(m.is_volume for m in parts)
    parts[index].apply_translation(.03*axis)
    assert not registered(parts)


def test_tower():
    counts = Counter()
    seats = Counter()
    for role,m in builder('narita')():
        counts[role] += 1
        if role=='pier':
            seats[m.bounds[1,1]] += 1
        if role=='yoke':
            seats[m.bounds[0,1]] -= 2
    assert seats==Counter({12:0,22:0,32:0})
    assert counts['yoke']==12 and counts['kusabi']==counts['hide']==24
    assert counts['stud']==960 and counts['lacquer']+counts['keyaki']==3840
    assert counts['kawara']+counts['cap']==17280 and counts['tread']==36
