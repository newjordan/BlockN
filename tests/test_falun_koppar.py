from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.falun_koppar import collar, members, line, R, PITCH
from core.architecture.timber_monuments import builder


def check(parts,draw=0):
    def corner(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    fork,bed,*pins = parts
    for s,pin in zip((-1,1),pins):
        for z in (-.2,.2):
            for x in (.65,1):
                for m in (fork,bed):
                    corner(m,(x*s,-.94,z))
        for z,y in product((-.08,.08),(-.72,-.56)):
            for x in (.65,1):
                corner(fork,(x*s,y+draw,z))
                corner(bed,(x*s,y,z))
            for x in (.45,1.32):
                corner(pin,(x*s,y,z))


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in collar(0)]
    check(parts)
    parts[i].apply_translation(np.eye(3)[d]*.06)
    with pytest.raises(AssertionError):
        check(parts)


def test_draw():
    parts = [m for _,m in collar()]
    check(parts,.012)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((2.4**2-.9**2)*.9+2*.12*.16**2)
    with pytest.raises(AssertionError):
        check([m for _,m in collar(-.012)],.012)


@pytest.mark.parametrize('turns',range(1,15))
def test_payout(turns):
    p = np.array(list(line(turns,4)))
    assert np.allclose(np.linalg.norm(p[:-1,:2],axis=1),R)
    assert np.allclose(p[-1,[0,2]],p[-2,[0,2]])
    assert np.allclose(np.diff(p[:-1,2]),PITCH/32)
    length = np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
    assert length==pytest.approx(4+14*np.hypot(2*np.pi*R,PITCH),rel=.0017)


def test_exchange():
    assert builder('falun_koppar') is members
    c = Counter(r for r,_ in members())
    assert c['fork']==c['bed']==14 and c['peg']==28 and c['lag']==168
    assert c['ore']==2107 and c['hemp']==3143 and c['post']==224
