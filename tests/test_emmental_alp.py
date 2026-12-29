from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.emmental_alp import scarf, rib, rise
from core.architecture.timber_monuments import builder


def fit(parts,w):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for c,key in zip((-.8,.8),parts[2:]):
        for s,d in product((-1,1),repeat=2):
            z = s*.55
            for y,m in zip((-.4,.4),parts):
                corner(m,(c+d*w*(1+c*z*.3),y,z))
                corner(key,(c+d*w*(1+c*s*.85*.3),y,s*.85))
    for p in product([0],[-.16,.16],[-.55,.55]):
        for m in parts[:2]:
            corner(m,p)


@pytest.mark.parametrize('w',[.12,.18,.24])
def test_stock(w):
    parts = [m for _,m in scarf(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(8*1.6*1.1+4*w*.8*.6)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in scarf()]
    parts[i].apply_translation(np.eye(3)[d]*.1)
    with pytest.raises(AssertionError):
        fit(parts,.18)


def test_arch_seams():
    parts = [m for _,m in rib(1.5)]
    for i,x in enumerate(range(-40,48,8)):
        for m in (parts[4*i+1],parts[4*i+4]):
            for y,z in product((-.8,.8),(-.55,.55)):
                assert np.linalg.norm(m.vertices-[x,rise(x)+y,1.5+z],axis=1).min()<1e-8


def test_alpabzug():
    c = Counter(r for r,m in builder('emmental_alp')())
    assert c['heel']==c['toe']==48 and c['key']==96 and c['spandrel']==48 and c['girder']==48
    assert c['post']==108 and c['board']==1664 and c['bell']==48*7
