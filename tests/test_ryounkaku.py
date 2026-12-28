from collections import Counter
import numpy as np
import pytest
from core.architecture.ryounkaku import T, belt, flight
from core.architecture.timber_monuments import builder


def fit(a,key,b):
    contacts = [np.min(np.linalg.norm(key.vertices[:,None]-m.vertices,axis=2),axis=1)<1e-8
                for m in (a,b)]
    return all(c.sum()==8 for c in contacts) and np.all(np.logical_or(*contacts))


@pytest.mark.parametrize('r',[5,7,9])
def test_ring(r):
    parts = [m for _,m in belt(r)]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(16*T*r*.92*.68)
    for i in range(0,16,2):
        assert fit(parts[i],parts[i+1],parts[(i+2)%16])


@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    p = [m for _,m in belt(7)][:3]
    assert fit(*p)
    p[i].apply_translation(.03*d)
    assert not fit(*p)


def test_ascent():
    t = [m.bounds for j in range(11) for role,m in flight(j) if role=='tread']
    np.testing.assert_allclose(np.array(t)[:,1,1],np.arange(1,265)*.1875)
    for i in range(24,264,24):
        assert np.allclose(t[i-1][:,0],t[i][:,0])
        assert t[i-1][:,2].mean()==-t[i][:,2].mean()


def test_tower():
    c = Counter(r for r,_ in builder('ryounkaku')())
    assert c['belt']==c['butterfly']==96
    assert c['tread']==264 and c['post']==192 and c['core']==176
    assert c['copper']+c['jade']==160*(9*4+2*20+33)
