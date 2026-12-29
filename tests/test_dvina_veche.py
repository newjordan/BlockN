from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.dvina_veche import course, T, hood, crown
from core.architecture.timber_monuments import builder


def fit(logs):
    for a,b in zip(logs,logs[1:]+logs[:1]):
        distance = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
        assert (distance<1e-8).sum()==12


@pytest.mark.parametrize('r,d',list(product([4,8,12],[0,.07,.13])))
def test_ring(r,d):
    logs = list(course(r,d))
    fit(logs)
    assert all(m.is_volume and m.body_count==1 for m in logs)
    assert sum(m.volume for m in logs)==pytest.approx(8*T*r*.6)


@pytest.mark.parametrize('i,a',list(product(range(8),range(3))))
def test_damage(i,a):
    logs = list(course(12))
    logs[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(logs)


def test_seams():
    for parts,n in (([m for r,m in hood(12,10) if r in ('snow','aspen','blue','pearl')],12),
                    ([m for _,m in crown(31)],12)):
        for i,m in enumerate(parts):
            for j in (i+1 if i%n!=n-1 else len(parts),i+n):
                if j<len(parts):
                    assert (np.linalg.norm(m.vertices[:,None]-parts[j].vertices,axis=2)<1e-7).sum()==4


def test_assembly():
    c = Counter(r for r,_ in builder('dvina_veche')())
    assert (c['foot'],c['table'],c['bench'],c['pier'])==(40,48,320,8)
    assert sum(c[k] for k in ('snow','aspen','blue','pearl'))==11520
    assert c['jade']+c['sea']+c['gold']==6250
