from collections import Counter
import numpy as np
import pytest
from core.architecture.bazam import file, span
from core.architecture.timber_monuments import builder


def fit(parts,n):
    y = (n-5)*.8
    lower,upper,key = parts
    for x in (-.36,.36):
        for sign,m in ((-1,lower),(1,upper)):
            for h,w in ((.26,.42),(.12,.42),(.12,.18),(0,.18)):
                for z in (-1-w,-1+w):
                    p = [x,y+sign*h,z]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
                    if h:
                        assert np.linalg.norm(key.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('n',range(5))
@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(n,i,axis):
    stock = list(file())
    parts = [stock[3*n+j][1] for j in (0,3,2)]
    fit(parts,n)
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,n)


def test_bearings():
    stock = list(file())
    assert sum(m.volume for _,m in stock)==pytest.approx(.72*(.8*(42+2.5*21)-.26*2))
    parts = list(span())[:297]
    for i in range(9):
        left,right,drop = [parts[i*33+j][1] for j in (15,31,32)]
        assert drop.volume==pytest.approx(.72*(10*.8+4*.26))
        for z,m in ((35,left),(47,right)):
            for u in (z,z+2):
                for x in (i-4.36,i-3.64):
                    for piece in (m,drop):
                        assert np.linalg.norm(piece.vertices-[x,-.26,u],axis=1).min()<1e-8


def test_island():
    c = Counter(r for r,_ in builder('bazam')())
    assert c['lock']==540 and c['beak']==324 and c['drop']==27
    assert c['hashira']==66 and c['kusabi']==132 and c['kawara']==18144
    assert sum(c.values())>40000
