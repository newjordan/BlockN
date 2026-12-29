from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.savonlinna_vene import floor_joint, members, strip, hull, beam
from core.architecture.timber_monuments import builder


def corner(m,p):
    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-9


def check(parts):
    keel,port,star,*pegs = parts
    for foot,pin,x,y in zip((port,star),pegs,(-.3,.3),(.48,.82)):
        for a,b,s in product((-.06,.06),(-.06,.06),(-1,1)):
            for m in (foot,keel):
                corner(m,(x+a,y+b,.3*s))
            for m in (keel,pin):
                corner(m,(x+a,y+b,s))
    for x,z in product((-.6,.6),(-.3,.3)):
        for m in (port,star):
            corner(m,(x,.65,z))


def test_filled_comb():
    parts = [m for _,m in floor_joint()]
    check(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4+1.2*.6*.7)
    assert parts[1].volume==pytest.approx((1.6*.7-.12**2)*.6)


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in floor_joint()]
    parts[i].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts)


def test_mismatched_lap():
    parts = [m for _,m in floor_joint()]
    parts[2] = dict(floor_joint(.72))['starboard']
    with pytest.raises(AssertionError):
        check(parts)


@pytest.mark.parametrize('z',range(-24,25,2))
def test_frame(z):
    for s,role in ((-1,'port'),(1,'starboard')):
        foot = dict(floor_joint())[role].apply_translation([0,0,z])
        for k in range(12):
            rib = strip(s,z-.3,.6,k/12,(k+1)/12,hull,.7)
            for v,d in product((z-.3,z+.3),(0,.7)):
                p = (s*(1.6+beam(v)*k/12),hull(k/12,v)+d,v)
                corner(foot,p)
                corner(rib,p)
            foot = rib


def test_fleet():
    assert builder('savonlinna_vene') is members
    n = Counter(r for r,_ in members())
    assert n['port']==n['starboard']==n['keel']==125 and n['peg']==250
    assert n['rib']==n['rafter']==3000 and n['bench']==3120
    assert n['copper']+n['snow']==25090
