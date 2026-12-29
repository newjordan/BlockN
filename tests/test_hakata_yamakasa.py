from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hakata_yamakasa import runner, grid, members, BARS
from core.architecture.timber_monuments import builder


def check(parts,t):
    def corner(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    pole = parts[0]
    for s,shoe,stop in zip((-1,1),parts[1::2],parts[2::2]):
        for x,y in product((-.2,.2),(1.14,1.26)):
            for z in (5,8):
                corner(pole,x,y,s*z)
            for z in (5+t,6+t):
                corner(shoe,x,y,s*z)
            for z in (8,8.16):
                corner(pole,np.sign(x)*.3,y,s*z)
                corner(stop,np.sign(x)*.45,y,s*z)
        assert np.min(abs(shoe.vertices[:,2]))>=5
        assert np.max(abs(shoe.vertices[:,2]))<=np.min(abs(stop.vertices[:,2]))


@pytest.mark.parametrize('i,d',list(product(range(5),range(3))))
def test_damage(i,d):
    parts = [m for _,m in runner()]
    check(parts,.55)
    parts[i].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        check(parts,.55)


@pytest.mark.parametrize('t',np.linspace(0,2,11))
def test_travel(t):
    parts = [m for _,m in runner(t)]
    check(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    track = 4*(.2*.14+.4*.12)+.2*.16*.12
    assert parts[0].volume==pytest.approx(18*.6**2-5*.6**2*.2-2*track)


def test_capture():
    with pytest.raises(AssertionError):
        check([m for _,m in runner(1,.15)],1)
    with pytest.raises(ValueError):
        list(runner(2.01))
    beams = [(r,m) for r,m in grid() if r in ('pole','cross')]
    for x,z in product(BARS,repeat=2):
        for dx,dz in product((-.3,.3),repeat=2):
            assert sum(np.any(np.all(np.isclose(m.vertices,(x+dx,1.4,z+dz)),axis=1)) for _,m in beams)==2


def test_race():
    assert builder('hakata_yamakasa') is members
    c = Counter(r for r,_ in members())
    assert c['shoe']==c['stop']==70 and c['pole']==c['cross']==35
    assert c['seat']==2016 and c['cord']==1320 and c['mast']==7
