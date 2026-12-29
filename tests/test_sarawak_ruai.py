from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sarawak_ruai import trestle
from core.architecture.timber_monuments import builder


def fit(parts,rake):
    tie,left,pin,right,key = parts
    for s,leg,peg in [(-1,left,pin),(1,right,key)]:
        for dx,y in product((-.12,.12),(6.48,6.72)):
            x = s*(6+rake*(6-y))+dx
            for m,zs in [(tie,(-.55,-.28,.28,.55)),(leg,(-.28,.28)),(peg,(-.94,.94))]:
                for z in zs:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-9
        for dx,y,z in product((-.42,.42),(6,7.2),(-.28,.28)):
            for m in (leg,tie):
                assert np.linalg.norm(m.vertices-[s*(6+rake*(6-y))+dx,y,z],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in trestle()]
    parts[i].apply_translation(np.eye(3)[d]*.05)
    with pytest.raises(AssertionError):
        fit(parts,.31)


@pytest.mark.parametrize('rake',[.18,.31,.46])
def test_stock(rake):
    parts = [m for _,m in trestle(rake)]
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(22*1.2*1.1+2*6*1.28*1.1+2*.78*.24**2)


def test_village():
    c = Counter(role for role,_ in builder('sarawak_ruai')())
    assert c['tie']==47 and c['belian']==c['key']==94
    assert c['mat']==220 and c['rafter']==3760 and c['tread']==96
