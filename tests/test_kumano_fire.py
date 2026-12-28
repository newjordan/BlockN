from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kumano_fire import collet
from core.architecture.timber_monuments import builder


def fitted(parts):
    shaft,socket,*slips = parts
    def touches(m,p):
        return np.any(np.all(np.isclose(m.vertices,p),axis=1))
    for y,r in [(0,.4),(1.4,.6)]:
        for i,j in product((-1,1),repeat=2):
            inner = [i*.2,y,j*.2]
            outer = [i*r,y,j*r]
            if not touches(socket,outer) or not touches(shaft,[i*.2,0,j*.2]):
                return False
            if sum(touches(m,inner) and touches(m,outer) for m in slips)!=2:
                return False
    return True


@pytest.mark.parametrize('index',range(6))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,delta):
    parts = [m for _,m in collet(4)]
    assert fitted(parts)
    parts[index].apply_translation(delta)
    assert not fitted(parts)


def test_release():
    shaft,socket,*slips = [m for _,m in collet(4)]
    assert all(m.is_volume for m in [shaft,socket,*slips])
    assert sum(m.volume for m in [socket,*slips])==pytest.approx((1.6**2-.4**2)*1.4)
    # Bottom corners of the rising slips pass through progressively wider bore.
    bore = [max(abs(x) for x,h,z in socket.vertices if h==y and abs(x)<.8)
            for y in (0,1.4)]
    for lift in np.linspace(0,1.4,57):
        for m in slips:
            v = m.vertices[m.vertices[:,1]==0][:,[0,2]]
            gap = np.interp(lift,[0,1.4],bore)-np.max(abs(v))
            assert gap==pytest.approx(lift/7)
    slips[0].apply_transform(np.diag([1,-1,1,1])).apply_translation([0,1.4,0])
    assert not fitted([shaft,socket,*slips])


def test_procession():
    c = Counter(r for r,_ in builder('kumano_fire')())
    assert c['shaft']==70 and c['slip']==280 and c['hoop']==3360
    assert c['tread']==168 and c['hashira']==108 and c['bark']+c['cedar']==27360
