from collections import Counter
import numpy as np
import pytest
from core.architecture.hida_school import jig
from core.architecture.timber_monuments import builder


def rectified(m):
    p = m.vertices.copy()
    p[:,1:] -= p[:,0,None]*[.38,.24]
    return p


def seated(parts):
    bed,blade,pin = map(rectified,parts)
    for points in (bed,blade):
        for x in (-1.2,-.75,.8,1.1):
            for z in (-.14,.14):
                for y in (.14,.52):
                    if not np.any(np.all(np.isclose(points,[x,y,z]),axis=1)):
                        return False
    for x in (-1.04,-.91):
        for y in (.24,.36):
            for points,w in ((bed,.44),(blade,.14),(pin,.65)):
                for z in (-w,w):
                    if not np.any(np.all(np.isclose(points,[x,y,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('index',range(3))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.02)
def test_damage(index,delta):
    parts = [m for _,m in jig()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_fit():
    bed,blade,pin = [m for _,m in jig()]
    assert all(m.is_volume for m in (bed,blade,pin))
    assert blade.volume==pytest.approx(3.2*.88*.24+(.75*.38-.13*.12)*.28)
    assert bed.volume+blade.volume+pin.volume==pytest.approx(3.2*.88*.76+.42*.13*.12)
    blade.apply_transform(np.diag([-1,1,-1,1]))
    assert not seated((bed,blade,pin))


def test_helix():
    c = Counter()
    heights = []
    for role,m in builder('hida_school')():
        c[role] += 1
        if role=='tread':
            heights.append(m.bounds[1,1])
    assert c['pattern']==c['pin']==c['cradle']==144
    assert c['mast']==48 and c['cap']+c['kawara']==18432
    assert c['board']+c['tread']==17280
    levels = np.array(heights).reshape(72,5,16)
    assert np.allclose(levels,np.arange(72)[:,None,None]*.56+np.arange(5)[None,:,None]*.14)
    assert np.allclose(levels[12:]-levels[:-12],6.72)
