from collections import Counter
import numpy as np
import pytest
from core.architecture.ukai import swivel
from core.architecture.timber_monuments import builder


def engaged(p):
    for i,(a,b) in enumerate([(-.5,-.26),(-.5,-.26),(-.6,-.5),(.26,.5),(.26,.5),(.5,.6),(-.5,.5),(-.26,-.2),(-.2,.2)]):
        m = p[i]
        if not np.allclose(m.bounds[:,1],[a,b]):
            return False
        if i in (1,4):
            if not np.allclose(m.bounds[:,[0,2]],[[-.5,.5],[.5,1.45]]):
                return False
        else:
            r = np.linalg.norm(m.vertices[:,[0,2]],axis=1)
            if not np.allclose(m.centroid[[0,2]],0) or not np.isclose(
                r.max() if i in (2,5,6) else r.min(),[.14,0,.23,.14,0,.23,.14,.155,.16][i]):
                return False
    return True


@pytest.mark.parametrize('i',range(9))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.025)
def test_damage(i,delta):
    p = [m for _,m in swivel(.5)]
    assert engaged(p)
    p[i].apply_translation(delta)
    assert not engaged(p)


def test_sweep():
    for angle in np.linspace(-np.pi/3,np.pi/3,73):
        p = [m for _,m in swivel(angle)]
        assert engaged(p)
        assert p[0].volume/.24+p[6].volume == pytest.approx(1)
        assert .16*np.cos(np.pi/16)>.14
        assert p[9].bounds[1,2]<0
        assert p[9].bounds[0,1]==pytest.approx(p[7].bounds[1,1])
        assert max(m.bounds[1,2] for m in p[10:])<-.8
        assert p[-1].centroid==pytest.approx([-3*np.sin(angle),-2.165,-3*np.cos(angle)])


def test_fleet():
    c = Counter(r for r,_ in builder('ukai')())
    assert c['pan']==c['pintle']==15 and c['cage']==240
    assert c['strake']==3600 and c['kawara']==25600
    assert c['kusabi']==300 and c['bridge']==10
