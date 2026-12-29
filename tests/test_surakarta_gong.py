from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.surakarta_gong import rack, stack, members
from core.architecture.timber_monuments import builder


def fit(parts):
    def touch(mesh,p):
        assert np.linalg.norm(mesh.vertices-p,axis=1).min()<1e-8
    for x,fork,dog in [(-2,*parts[:2]),(2,*parts[2:4])]:
        for u,z in product((x-.24,x+.24),(-.14,.14)):
            for m in (fork,parts[-1]):
                touch(m,[u,3.1,z])
        for u,y,z in product((x-.09,x+.09),(3.42,3.6),(-.32,.32)):
            touch(fork,[u,y,z])
            touch(dog,[u,y,1.5*z])
            if y==3.42:
                touch(parts[-1],[u,y,np.sign(z)*.14])


@pytest.mark.parametrize('index,axis',list(product(range(5),range(3))))
def test_displaced(index,axis):
    parts = [m for r,m in rack() if r in ('fork','dog','yoke')]
    fit(parts)
    parts[index].apply_translation(.035*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock_and_filled_notch():
    parts = [m for r,m in rack() if r in ('fork','dog','yoke')]
    assert all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx(.48*.64*3.78-.68*.28*.48-.18**2*.36)
    assert parts[-1].volume==pytest.approx(.28*(5.2*.5-2*(.48*.1+.18*.08)))
    v = parts[-1].vertices
    v[np.isclose(v[:,1],3.42),1] = 3.49
    with pytest.raises(AssertionError):
        fit(parts)


def test_laps():
    stock = list(stack(14))
    for i in range(9):
        course = stock[4*i:4*i+4]
        for role,m in course:
            length = (13.3 if role=='long' else 9.3)+.34*i
            assert m.is_volume and m.volume==pytest.approx(length*.6*.4-2*.6**2*.2)
        for (_,a),(_,b) in product(course[::2],course[1::2]):
            common = set(map(tuple,a.vertices)) & set(map(tuple,b.vertices))
            assert len([p for p in common if np.isclose(p[1],14.2+.4*i)])==4


def test_court():
    assert builder('surakarta_gong') is members
    counts = Counter(r for r,_ in members())
    assert counts['ridge']==5 and counts['saka']==20
    assert counts['long']==counts['short']==90
    assert counts['gong']==counts['yoke']==50 and counts['dog']==100
    assert counts['brass']==945
