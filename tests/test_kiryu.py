from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kiryu import members, picker
from core.architecture.timber_monuments import builder


def check(parts,x):
    race,left,right,fork,shuttle,peg = parts
    assert np.allclose(race.bounds,[[-2.6,0,-.32],[2.6,.34,.32]])
    assert np.allclose(left.bounds,[[-2.8,0,-.32],[-2.6,.34,.32]])
    assert np.allclose(right.bounds,[[2.6,0,-.32],[2.8,.34,.32]])
    assert left.bounds[1,0]<=fork.bounds[0,0]+1e-9 and fork.bounds[1,0]<=right.bounds[0,0]+1e-9
    for u,h,s in product((-.06,.06),(.55,.67),(-1,1)):
        for mesh,d in ((fork,.09),(shuttle,.09),(peg,.28)):
            assert np.linalg.norm(mesh.vertices-[x+u,h,s*d],axis=1).min()<1e-9
    for h,w in ((.1,.2),(.24,.2),(.24,.1),(.34,.1)):
        for mesh,u in ((fork,x+.4),(race,2.6)):
            assert np.linalg.norm(mesh.vertices-[u,h,w],axis=1).min()<1e-9


@pytest.mark.parametrize('x',np.linspace(-2.2,2.2,23))
def test_travel(x):
    parts = [m for _,m in picker(x)]
    check(parts,x)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    empty = (5.2-.8)*(.4*.14+.2*.1)
    gross = 5.6*.64*.34+.8*.4*.4+1.7*.09*.18+.16*.12**2
    assert sum(m.volume for m in parts)+empty==pytest.approx(gross)


@pytest.mark.parametrize('i,d',list(product(range(6),range(3))))
def test_displaced(i,d):
    parts = [m for _,m in picker()]
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,0)


def test_crushed_tongue():
    with pytest.raises(AssertionError):
        check([m for _,m in picker(throat=.06)],0)
    with pytest.raises(ValueError):
        list(picker(2.21))


def test_halls():
    assert builder('kiryu') is members
    counts = Counter(r for r,_ in members())
    assert counts['race']==counts['fork']==counts['peg']==168
    assert counts['heddle']==168*73 and counts['glass']==2240
    assert counts['kusabi']==448
