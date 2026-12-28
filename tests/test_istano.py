from collections import Counter
import numpy as np
import pytest
from core.architecture import istano
from core.architecture.timber_monuments import builder


def fits(post,key,beam):
    # Compare the four transverse section lines at the mouth and shoulder.
    p,k,b = (m.vertices for m in (post,key,beam))
    def edge(points,x,y,depth):
        row = points[np.isclose(points[:,0],x)&np.isclose(points[:,1],y)]
        return len(row)==2 and np.allclose(sorted(row[:,2]),[-depth,depth])
    for y,x in ((5,.19),(5.52,.29)):
        if not edge(p,x,y,.24) or not edge(p,-.15,y,.24):
            return False
        if not all(edge(b,u,y,8.7) for u in (-.15,.15)):
            return False
    return all(edge(k,x,y,.3) and edge(k,.15,y,.3) and
               np.isclose((x-.19)*.52,(y-5)*.1) for y,x in ((5,.19),(5.65,.315)))


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('piece',range(3))
def test_damage(axis,piece):
    parts = [m for _,m in istano.fork(0,0,5)]
    parts.append(next(istano.house())[1].apply_translation((30,0,0)))
    assert fits(*parts)
    parts[piece].apply_translation(.04*axis)
    assert not fits(*parts)


def test_palace():
    counts = Counter(role for role,_ in builder('istano')())
    assert counts['fork']==counts['drive']==counts['pillar']==98
    assert counts['tip']==8 and counts['king']==22
    assert counts['rib']==(63+11*2)*36
    assert counts['tread']==30 and counts['leaf']==53*16
