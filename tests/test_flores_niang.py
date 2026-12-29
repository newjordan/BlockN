from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.flores_niang import king, LEVELS, radius
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for n,h in enumerate(LEVELS):
        for x,z,s in product((-.12,.12),(-.32,.32),(-1,1)):
            p = [-z if n%2 else x,h-.4+s*(.12-d*z),x if n%2 else z]
            for m in (parts[-1],parts[2*n],parts[2*n+1]):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('d',[0,.032,.075])
def test_joint(d):
    parts = [m for _,m in king(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 32*1.5**2+sum((2*(radius(h)-.9)-1.5)*.8*.64+.7*.24**2 for h in LEVELS)
    assert sum(m.volume for m in parts)==pytest.approx(stock)


@pytest.mark.parametrize('i,a',list(product(range(9),range(3))))
def test_fault(i,a):
    parts = [m for _,m in king()]
    parts[i].apply_translation(.04*np.eye(3)[a])
    with pytest.raises(AssertionError):
        fit(parts,.032)


def test_village():
    c = Counter(r for r,_ in builder('flores_niang')())
    assert c['mast']==7 and c['tie']==c['drift']==28
    assert c['rib']==4032 and c['hoop']==6048
    assert c['straw']+c['rush']+c['palm']==11956
