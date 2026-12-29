from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.nara_mantoro import balance, members, tree
from core.architecture.timber_monuments import builder


def fit(parts):
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    arm,stem,key = parts
    for x,s in product((-.24,.24),(-1,1)):
        for m in (arm,stem):
            corner(m,x,0,s*.22)
        for y in (0,-.24+.09*x):
            corner(stem,x,y,s*.1)
        a = np.sign(x)*.94
        for y in (0,-.24+.09*a):
            corner(key,a,y,s*.1)


@pytest.mark.parametrize('i,d',list(product(range(3),range(3))))
def test_damage(i,d):
    parts = [m for _,m in balance()]
    fit(parts)
    parts[i].apply_translation(np.eye(3)[d]*.03)
    with pytest.raises(AssertionError):
        fit(parts)


def test_rake():
    parts = [m for _,m in balance()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(10*.72*.56+.48*.44*(2.55-.56)+(1.88-.48)*.2*.24)
    with pytest.raises(AssertionError):
        fit([*parts[:2],list(balance(rake=-.09))[-1][1]])


@pytest.mark.parametrize('length',np.linspace(1.3,5.4,12))
def test_moments(length):
    pieces = list(tree(length))
    for role in ('flame','bronze','chain','arm'):
        stock = [m for r,m in pieces if r==role]
        moment = sum(m.volume*m.center_mass for m in stock)
        assert np.allclose(moment[[0,2]],0)
    for _,m in pieces[3:]:
        assert m.bounds[1,1]<=1e-8


def test_ascent():
    assert builder('nara_mantoro') is members
    c = Counter(r for r,_ in members())
    assert c['arm']==c['tusk']==c['drop']==189
    assert c['flame']==252 and c['ridge']==16 and c['kawara']==20800
