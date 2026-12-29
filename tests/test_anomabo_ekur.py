from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.anomabo_ekur import sling
from core.architecture.timber_monuments import builder


def check(parts,pitch):
    tie,post,*keys = parts
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y,z in product((-.5,.5),(9,10),(-.32,.32)):
        for m in (tie,post):
            corner(m,x,y,z)
    for key,s in zip(keys,(-1,1),strict=True):
        for x,z in product((.14,.4),(-1,1)):
            for m,d in ((post,.32*z),(key,z)):
                corner(m,s*x,10,d)
                corner(m,s*x,10.4+s*pitch*d,d)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in sling()]
    parts[i].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.12)


@pytest.mark.parametrize('pitch',[.05,.12,.23])
def test_sling(pitch):
    parts = [m for _,m in sling(pitch)]
    check(parts,pitch)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        20*1.2+1.32*.96*3+.64*.8+2*.26*.4*(2-.64))


def test_halls():
    c = Counter(role for role,m in builder('anomabo_ekur')())
    assert c['tusk']==78 and c['sling']==39
    assert c['rib']==1872 and c['seat']==126 and c['pile']==495
