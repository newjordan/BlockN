from collections import Counter
import numpy as np
import pytest
from core.architecture.inamura import landing_joint, flight, landing
from core.architecture.timber_monuments import builder


def aligned(post,arm,pin):
    for z in (-.4,-.16,-.06,.06,.16,.4):
        for x in (-.07,.07):
            for y in (-.6,-.46):
                p = [x+.02*(abs(z)<.1),y,z]
                for m in (pin,post if abs(z)>=.16 else arm):
                    if not np.isclose(m.vertices,p).all(1).any():
                        return False
    return True


@pytest.mark.parametrize('height',[2.5,4,5.5,7,6])
@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',np.eye(3))
def test_drawbore(height,part,axis):
    pieces = [m for _,m in landing_joint(height)]
    assert aligned(*pieces)
    assert pieces[2].volume==pytest.approx(.14**2*1.08)
    assert pieces[0].volume==pytest.approx(.64*height-.8*.66*.32-.48*.14**2)
    pieces[part].apply_translation(.03*axis)
    assert not aligned(*pieces)


def test_walk():
    boards = [m for r,m in flight(1.5) if r=='tread']
    for i,m in enumerate(boards):
        assert np.allclose(m.bounds[:,0],[-10+.2*i,-9.8+.2*i])
        assert np.allclose(m.bounds[:,1],[.015*i-.2,.015*(i+1)])
    assert sum(m.volume for r,m in landing(6) if r=='board')==pytest.approx((25-2*.64)*.2)
    c = Counter(r for r,m in builder('inamura')())
    assert c['pier']==c['arm']==c['peg']==32
    assert c['tread']==1700 and c['kawara']==12288 and c['rib']==4096
