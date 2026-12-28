from collections import Counter
import numpy as np
import pytest
from core.architecture.shinchi import vertebra
from core.architecture.timber_monuments import builder


def joint(a,b):
    return [m for _,m in vertebra(a,b)]


def fits(p):
    if not np.allclose(p[0].bounds,[[-.33,-.32,-.18],[.33,.32,.18]]):
        return False
    for s,i in [(-1,1),(1,5)]:
        tongue,pin,near,far = p[i:i+4]
        if not np.allclose(pin.bounds.mean(0),[s*.65,0,0]):
            return False
        for m,z in [(tongue,.18),(near,-.18),(far,.46)]:
            v = m.vertices-[s*.65,0,0]
            bore = v[np.isclose(np.linalg.norm(v[:,:2],axis=1),.12)]
            if len(bore)!=48 or not np.isclose(bore[:,2].max(),z):
                return False
    return True


@pytest.mark.parametrize('i',range(9))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(i,d):
    p = joint(.41,-.35)
    assert fits(p)
    p[i].apply_translation(d)
    assert not fits(p)


def test_pitch():
    for a in np.linspace(-.5,.5,41):
        p = joint(a,-a)
        assert fits(p) and all(m.is_volume for m in p)
        for i in (1,5):
            t,pin,l,r = p[i:i+4]
            assert np.isclose(t.volume+l.volume+r.volume+pin.volume*.92/1.1,.64**2*.92)
            assert l.bounds[1,0]<0 if i==1 else l.bounds[0,0]>0


def test_palace():
    c = Counter(r for r,m in builder('shinchi')())
    assert c['cord']==125 and c['pin']==250 and c['fork']==500
    assert c['hoop']==3840 and c['post']==100 and c['kawara']==19296
