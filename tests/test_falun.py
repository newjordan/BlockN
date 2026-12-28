from collections import Counter
from math import pi, sin, cos
import numpy as np
import pytest
from core.architecture.falun import relay, train
from core.architecture.timber_monuments import builder


def eye(m,p,z):
    d = np.linalg.norm(m.vertices[:,:2]-p[:2],axis=1)
    return np.isclose(d,.164).sum()==64 and abs(m.centroid[2]-z)<1e-7


def seated(parts):
    joints = [[0,1,4,5],[0,2],[1,2,3],[3,6]]
    planes = [.17,-.17,.84,-.51,-.51,.51,-.17]
    for pin,ids,z in zip(parts[7:],joints,[0,.34,.17,-.34]):
        p = pin.bounds.mean(0)
        if abs(p[2]-z)>1e-7 or not all(eye(parts[i],p,planes[i]) for i in ids):
            return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('i',range(11))
def test_damage(i,axis):
    parts = [m for _,m in relay(.19)]
    assert seated(parts)
    parts[i].apply_translation(axis*.02)
    assert not seated(parts)


def test_stroke():
    for a in np.linspace(-.24,.24,25):
        pieces = list(train(a))
        for i in range(5):
            parts = [m for _,m in pieces[12*i:12*i+11]]
            assert seated(parts) and all(m.is_volume for m in parts)
            ram = parts[6]
            assert 0<ram.bounds[0,1]<2<ram.bounds[1,1]
            assert ram.bounds[:,0].mean()==pytest.approx(14*(i-2)+2.4)
            assert parts[10].centroid[1]==pytest.approx(10+2.4*sin(a)-np.sqrt(49-(2.4-2.4*cos(a))**2))
            if i<4:
                draw = pieces[12*i+11][1]
                for j in (i,i+1):
                    assert eye(draw,pieces[12*j+8][1].centroid,.51 if i%2 else -.17)
                assert draw.volume==pytest.approx(.3*(14.58*.58-32*.164**2*sin(pi/16)))
                assert .16<.164*cos(pi/32)


def test_works():
    c = Counter(k for k,_ in builder('falun')())
    assert c['draw']==12 and c['ram']==15 and c['pin']==60
    assert c['stave']==360 and c['shake']==15360 and c['copper']==3840
