from collections import Counter
import numpy as np
import pytest
from core.architecture.prejmer import corbel, tower
from core.architecture.timber_monuments import builder


def fits(post,nose,peg):
    for part,width in ((post,.36),(nose,.16)):
        points = peg.vertices[np.isclose(abs(peg.vertices[:,0]-peg.bounds.mean(0)[0]),width)]
        if len(points)!=8 or not all(np.isclose(part.vertices,p).all(1).any() for p in points):
            return False
    return True


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_drawbore(part,axis):
    joint = [m for _,m in corbel()]
    assert fits(*joint)
    joint[part].apply_translation(.03*axis)
    assert not fits(*joint)


def test_straight_pin_fails():
    post,nose,_ = [m for _,m in corbel()]
    assert not fits(post,nose,list(corbel(0))[-1][1])
    treads = [m.bounds for r,m in tower() if r=='tread']
    np.testing.assert_allclose([b[1,1] for b in treads],np.arange(1,121)*.175)
    for i,b in enumerate(treads):
        if i%10:
            assert abs(b[0,2]-treads[i-1][0,2])==pytest.approx(.35)


def test_refuge():
    c = Counter(r for r,m in builder('prejmer')())
    assert c['door']==143*6 and c['bin']==143*7
    assert c['jamb']==c['nose']==c['peg']==120
    assert c['tread']==480
