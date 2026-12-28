from collections import Counter
import numpy as np
import pytest
from core.architecture.uwa import shoe, K, sail
from core.architecture.timber_monuments import builder


def seated(parts):
    ring,arm,key = parts
    x,y,z = ring.vertices.T
    bore = (abs(x)<.4)&(abs(y-17.8)<.5)
    if not (np.allclose(abs(x[bore]),.24) and np.allclose(abs(y[bore]-17.8),.3)
            and np.allclose(abs(z[bore]+6.5),.5)):
        return False
    for mesh in (arm,key):
        x,y,z = mesh.vertices.T
        slot = (abs(x)<.15)&(z>-6.1)&(z<-5.6)
        if not (np.allclose(abs(x[slot]),.1) and np.allclose(z[slot],
                np.where(z[slot]<-5.9,-6,-5.76+.14*(y[slot]-17.8)))):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('index',range(3))
def test_damage(axis,index):
    parts = [m for _,m in shoe()]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_lock():
    ring,arm,key = [m for _,m in shoe()]
    assert all(m.is_volume for m in (ring,arm,key))
    assert ring.volume == pytest.approx(13*K*1.6-.48*.6)
    assert arm.volume == pytest.approx(.72+.48*.6*1.6-.2*.6*.24)
    assert key.volume == pytest.approx(.2*1.36*.24)
    for lift in np.linspace(0,.97,41):
        for y in (max(17.5,17.12+lift)+.001,18.099):
            section = key.section([0,1,0],[0,y-lift,0])
            assert section.vertices[:,2].max() == pytest.approx(-5.76+.14*(y-17.8-lift))
            assert section.vertices[:,2].max() <= -5.76+.14*(y-17.8)+1e-9


def test_folds():
    for a in range(6,30):
        m = sail(a,a+1,0,1,20,.16)
        assert m.volume == pytest.approx((a+.5)*K*.16)
        x,y,z = m.vertices.T
        assert np.allclose(abs(y[x>0]-.32*(z[x>0]+6)-20.08),.08)


def test_arena():
    n = Counter(r for r,_ in builder('uwa')())
    assert n['ring']==n['shoe']==n['tusk']==24
    assert n['web']==240 and n['tread']==216 and n['board']==1296
    assert n['cap']+n['kawara']==23040
