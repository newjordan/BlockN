from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gondar_selam import crown, fold, turn, T, SLOPES
from core.architecture.timber_monuments import builder


def corner(m,x,y,z):
    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


def inspect(parts,p):
    ring,ray,*pins = parts
    for n,pin in enumerate(pins):
        h,r = 19.35+.7*n,5.8+.4*n
        for s,t,u in product((-1,1),repeat=3):
            z = r+p*u
            for m in (pin,ring):
                corner(m,s*T*z,h+p*t,z)
            for m in (ray,ring):
                corner(m,s*.21,h+p*t,z)
                corner(m,s*.21,h+.2*t,6.5)


@pytest.mark.parametrize('pitch',SLOPES)
@pytest.mark.parametrize('p',[.04,.07,.095])
def test_joint(pitch,p):
    parts = [m for _,m in crown(pitch,p)]
    inspect(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 12*T*1.4+17.5*.74*1.4+2*.2*.42*.4
    assert sum(m.volume for m in parts)==pytest.approx(stock)
    neighbor = turn(parts[0].copy(),1)
    for y,z in product((19,20.4),(5.5,6.5)):
        for m in (parts[0],neighbor):
            corner(m,z*T,y,z)


@pytest.mark.parametrize('pitch',SLOPES)
@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(pitch,i,k):
    parts = [m for _,m in crown(pitch)]
    parts[i].apply_translation(.025*np.eye(3)[k])
    with pytest.raises(AssertionError):
        inspect(parts,.07)


def test_rays():
    from core.architecture.kigumi import _U, _W
    for i in range(24):
        for j in range(50):
            r = 6.5+.35*(j+_W)
            a = turn(fold(i,_U,r,0,.14),i)
            b = turn(fold((i+1)%24,_U,r,0,.14),(i+1)%24)
            np.testing.assert_allclose(a.vertices[_U==1],b.vertices[_U==0],atol=1e-12)
    c = Counter(role for role,_ in builder('gondar_selam')())
    assert c['ray']==c['ring']==24 and c['pin']==48
    assert c['post']==48 and c['lining']==1200
    assert sum(c[r] for r in ('copper','reed','straw','honey'))==12000
