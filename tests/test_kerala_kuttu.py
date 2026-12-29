from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kerala_kuttu import pendant
from core.architecture.timber_monuments import builder


def check(parts,pitch):
    tie,drop,heel,slide = parts
    def corner(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y,z in product((-.36,.36),(8,8.8),(-.28,.28)):
        for m in (tie,drop):
            corner(m,x,y,z)
    for x,z in product((-.2,.2),(-1,1)):
        for m,h in ((heel,7.6),(slide,8)):
            corner(m,x,h,z)
            corner(m,x,7.8+pitch*z,z)
            corner(drop,x,h,z*.28)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in pendant()]
    parts[i].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.09)


@pytest.mark.parametrize('pitch',[.05,.09,.15])
def test_fold(pitch):
    parts = [m for _,m in pendant(pitch=pitch)]
    check(parts,pitch)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        24*.8*1.04+.72*.56*(8-7.18)+1.12*.88*(21-8.8)+.4*.4*(2-.56))


def test_precinct():
    c = Counter(role for role,m in builder('kerala_kuttu')())
    assert c['drop']==c['heel']==c['slide']==15
    assert c['copper']+c['rose']+c['oxide']==20800
    assert c['mat']==800 and c['principal']==30
