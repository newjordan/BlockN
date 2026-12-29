from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.reuss_bogen import bent, ROWS, R, STEP
from core.architecture.timber_monuments import builder


def seats(parts):
    cap = parts[0]
    for i,z in enumerate(ROWS):
        pile,key = parts[1+2*i:3+2*i]
        for s,t in product((-1,1),repeat=2):
            for m in (cap,pile):
                for h in (0,1):
                    assert np.min(np.linalg.norm(m.vertices-[s*.32,h,z+t*.32],axis=1))<1e-8
            for m,w in ((cap,.64),(pile,.32),(key,.94)):
                for y in (.38,.62):
                    p = [s*w,y+s*w*.05,z+t*.14]
                    assert np.min(np.linalg.norm(m.vertices-p,axis=1))<1e-8


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_damage(i,d):
    parts = [m for _,m in bent()]
    parts[i].apply_translation(np.eye(3)[d]*.05)
    with pytest.raises(AssertionError):
        seats(parts)


def test_stock():
    parts = [m for _,m in bent()]
    seats(parts)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(12.8+3*(9*1.04**2+.6*.24*.28))


def test_arc():
    c = Counter()
    seams = []
    for role,m in builder('reuss_bogen')():
        c[role]+=1
        if role=='stringer':
            seams.append(m.vertices[m.vertices[:,1]==1])
    assert c['capbeam']==33 and c['pile']==c['drift']==99
    assert c['snow']==1344 and c['kawara']==19440 and c['board']==576
    for i,z in enumerate(ROWS):
        for j,base in enumerate(seams[i::3]):
            for n,t in product((j-16,j-15),(-.36,.36)):
                r = R-z+t
                p = [r*np.sin(n*STEP),1,R-r*np.cos(n*STEP)]
                assert np.min(np.linalg.norm(base-p,axis=1))<1e-8
    assert len(seams)==96
