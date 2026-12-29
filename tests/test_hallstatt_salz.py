from collections import Counter
import numpy as np
import pytest
from core.architecture.hallstatt_salz import brake, sockets, members, grade, pier
from core.architecture.timber_monuments import builder


def joint():
    return [m for _,m in (*sockets(),*brake())]


def fit(parts):
    for i,z in enumerate((-1,1)):
        for h,r,host in ((-.4,.12,i),(0,.2,i),(.3,.2,2),(.8,.2,2)):
            for x in (-r,r):
                for w in (z-.16,z+.16):
                    for m in (parts[host],parts[i+3]):
                        assert np.linalg.norm(m.vertices-[x,h,w],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    p = joint()
    fit(p)
    p[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(p)


def test_release():
    p = joint()
    assert all(m.is_volume for m in p)
    assert sum(m.volume for m in p)==pytest.approx(2*1.5*.76*.6+.88*.5*4.6+2*.32*(.4*.3+.6*.2))
    for t in np.linspace(0,.5,51):
        for _,m in list(brake(t))[1:]:
            x,y,z = m.vertices.T
            assert np.all(abs(x[y<=0])<=.2+.2*y[y<=0]+1e-9)
            assert np.all(abs(x[y<.8])<=.2)
            assert y.min()<.3
            if t==.5:
                assert y.min()>0
    with pytest.raises(ValueError):
        list(brake(.6))


def test_bearings():
    for u in range(-39,40,3):
        x,h,z,_ = np.array(grade(7))@[u,-1,4,1]
        top = pier(x,z,h).vertices
        local = (top[top[:,1]>0]-[0,20,7])@np.array(grade(7))[:3,:3]
        assert np.allclose(local[:,1],-1) and np.all(abs(local[:,0]-u)<.4)
    assert builder('hallstatt_salz') is members
    c = Counter(r for r,m in members())
    assert c['pier']==324 and c['sleeper']==162 and c['tower']==26
    assert c['dog']==12 and c['rack']==636 and c['salt']==210
    assert c['shake']+c['copper']+c['slate']==50256
