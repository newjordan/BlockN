from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.pohja_tuki import lock, rib
from core.architecture.timber_monuments import builder


def fit(parts,d):
    def hit(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for i,s in enumerate((-1,1)):
        inner,outer,*returns = parts[4*i:4*i+4]
        for a,h in product((-1,1),(.24,.96)):
            for m,x in [(inner,8.2),(outer,9.8)]:
                for b in (-1,1):
                    hit(m,(s*x+b*.2,h,a*.26))
            for x in (10,10.24+d*(h-.6)):
                for m in (parts[8],parts[9+i]):
                    hit(m,(s*x,h,a*.13))
        for m,t in zip(returns,(-1,1)):
            for x in (8.4,9.6):
                hit(m,(s*x,0,t))


@pytest.mark.parametrize('d',[.03,.08,.12])
def test_stock(d):
    parts = [m for _,m in lock(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    shell = 2*(4-1.2**2)*1.2
    assert sum(m.volume for m in parts)==pytest.approx(shell+(21.4-1.6)*.72*.52+2*.24*.26*(1.14-.72))


@pytest.mark.parametrize('i,k',list(product(range(11),range(3))))
def test_damage(i,k):
    parts = [m for _,m in lock()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts,.08)


def test_cross():
    counts = Counter()
    stations = set()
    for role,m in builder('pohja_tuki')():
        counts[role] += 1
        if role=="king":
            assert m.bounds[0,1]==pytest.approx(10.4+.36)
        if role=='tie':
            x,y,z = m.bounds.mean(0)
            assert y==pytest.approx(10.4)
            stations.add((round(x),round(z)))
        if role=='plate' and m.bounds[0,1]==11:
            assert m.bounds[1,1]==pytest.approx(rib(9)-.55)
    assert stations=={(s*x,0) for s in (-1,1) for x in range(12,40,5)}|{(0,s*z) for s in (-1,1) for z in range(12,30,5)}
    assert counts['crib']==40*18*4 and counts['tusk']==40
    assert counts['frame']==400 and counts['tar']+counts['slate']==20480
