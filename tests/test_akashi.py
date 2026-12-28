from collections import Counter
import numpy as np
import pytest
from core.architecture.akashi import mount, rotor, POLE
from core.architecture.timber_monuments import builder


def audit(parts,s):
    for role,y in [('cap',.18),('bed',-.18)]:
        m = parts[role]
        assert m.is_volume
        assert np.allclose(m.bounds.mean(0),[7.4*s,y,0])
        radius = np.linalg.norm(m.vertices[:,1:],axis=1)
        assert np.isclose(radius,.205).sum()==34
        assert min(radius)*np.cos(np.pi/32)>.2
    shaft = parts['journal']
    assert np.allclose(shaft.bounds.mean(0),[6.64*s,0,0])
    assert np.max(np.linalg.norm(shaft.vertices[:,1:],axis=1))==pytest.approx(.2)
    for name,x in [('inner',6.96),('outer',7.84)]:
        m = parts[name]
        assert np.allclose(m.bounds.mean(0),[s*x,0,0])
        assert min(abs(m.vertices[:,0]-7.4*s))==pytest.approx(.35)
    for i in range(2):
        v = parts[str(i)].vertices
        assert np.allclose((v@POLE[:3,:3].T)[[0,1,4,5],1],-7)
        assert np.allclose(v[[2,3,6,7],1],-.36)
        assert np.allclose(v[[2,3,6,7],0].mean(),7.4*s+.3*i-.15)
        assert np.isclose(v[:,2].mean(),0)


def assembly(s,stock):
    cap,bed,a,b = [m for r,m in mount(s)]
    shaft,inner,outer = [m for r,m in stock if r in ('journal','collar') and s*m.bounds.mean(0)[0]>0]
    return dict(cap=cap,bed=bed,journal=shaft,inner=inner,outer=outer,**{'0':a,'1':b})


@pytest.mark.parametrize('role','cap bed journal inner outer 0 1'.split())
@pytest.mark.parametrize('s',[-1,1])
@pytest.mark.parametrize('axis',range(3))
def test_damage(role,s,axis):
    parts = assembly(s,list(rotor(.8)))
    parts[role].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        audit(parts,s)


def test_rotation():
    for a in np.linspace(0,2*np.pi,49):
        stock = list(rotor(a))
        for s in (-1,1):
            parts = assembly(s,stock)
            audit(parts,s)
            assert parts['cap'].volume+parts['bed'].volume==pytest.approx(.6*(.72**2-16*.205**2*np.sin(np.pi/16)))
        for j,r in enumerate(('lunar','solar','stellar')):
            ring = [m.vertices for name,m in stock if name==r]
            assert len(ring)==32
            assert np.allclose(np.array(ring)[:,[2,3,6,7]],np.roll(ring,-1,axis=0)[:,[0,1,4,5]])
            assert np.max(np.linalg.norm(ring,axis=2))<4+j


def test_towers():
    c = Counter(r for r,m in builder('akashi')())
    assert c['moon']==5 and c['journal']==c['bed']==10
    assert c['nuki']==160 and c['kusabi']==640 and c['tread']==800
    assert c['kawara']==28000 and c['taruki']==14000
