from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.savonia_terva import trestle, barrel, members, sector
from core.architecture.timber_monuments import builder


def check(p,draw):
    for m,xs in zip(p,[(-1.7,-.98,-.66,.66,.98,1.7),(-.98,-.66),(),(.66,.98),(),
                       (-1.88+draw,1.88+draw)]):
        for x,y,z in product(xs,(-.16,-.08),(-.065,.065)):
            assert np.linalg.norm(m.vertices-[x,y,z+.07*x],axis=1).min()<1e-9
    for m,x in zip(p[2:5:2],(-.82,.82)):
        assert np.allclose(m.bounds,[[x-.19,-1.6,-.22],[x+.19,-.54,.22]])


@pytest.mark.parametrize('draw',np.linspace(0,3.6,21))
def test_draw(draw):
    p = [m for _,m in trestle(draw)]
    check(p,draw)
    assert all(m.is_volume for m in p)
    assert sum(m.volume for m in p[:5])==pytest.approx(
        3.4*.54*.6+2*4*.44*.28+2*.38*1.06*.44-3.4*.08*.13)


@pytest.mark.parametrize('i,k',list(product(range(6),range(3))))
def test_damage(i,k):
    p = [m for _,m in trestle()]
    p[i].apply_translation(.012*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(p,0)


@pytest.mark.parametrize('d',np.linspace(-1,1,17))
def test_roll(d):
    tun,left,right,bung = [m for _,m in barrel(d)]
    assert tun.bounds[0,1]>.28
    for tyre,x in zip((left,right),(-.82,.82)):
        assert np.allclose(tyre.bounds[:,0],[x-.12,x+.12])
        assert .28-1e-9<=tyre.bounds[0,1]<=.28+.96*(1-np.cos(np.pi/32))
    assert np.allclose(bung.center_mass[1:],[1.24+.57*np.cos(d/.96),d+.57*np.sin(d/.96)])


def test_arch_and_piers():
    ribs = [sector(i*np.pi/32,(i+1)*np.pi/32,11.2,12,0,.48) for i in range(32)]
    for m,n in zip(ribs,ribs[1:]):
        assert np.sum(np.linalg.norm(m.vertices[:,None]-n.vertices,axis=2)<1e-8)==4
    assert builder('savonia_terva') is members
    c = Counter(r for r,_ in members())
    assert c['spline']==480 and c['skid']==960 and c['mast']==202
    assert c['rib']==3232 and c['shake']+c['copper']==18912
    assert c['tyre']==2*c['tun'] and c['tun']>300
