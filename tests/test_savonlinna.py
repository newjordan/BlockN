from collections import Counter
import numpy as np
import pytest
from core.architecture.savonlinna import splice, peak
from core.architecture.timber_monuments import builder


def seated(parts):
    for s in (-1,1):
        heel,hook,left,right = parts[0:4] if s<0 else parts[4:]
        def corner(m,x,y,z):
            return np.any(np.all(np.isclose(m.vertices,[x+.15*s,y,z+.19*s]),axis=1))
        for m in (heel,hook):
            for x in np.arange(-3,3)*.3:
                for z in (-.19,.19):
                    if not all(corner(m,x,y,z) for y in (.3,.5)):
                        return False
        for drift,c in ((left,-1.2),(right,1.2)):
            for x in (c-.07,c+.07):
                for z in (-.07,.07):
                    for m,y in ((heel,0),(hook,.8),(drift,-.16),(drift,.96)):
                        if not corner(m,x,y,z):
                            return False
    return True


@pytest.mark.parametrize('index',range(8))
@pytest.mark.parametrize('delta',np.vstack((np.eye(3),-np.eye(3)))*.02)
def test_damage(index,delta):
    parts = [m for _,m in splice()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_fit():
    parts = [m for _,m in splice()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(4*.8*.76+4*.14**2*.32)
    parts[0],parts[4] = parts[4],parts[0]
    parts[0].apply_translation([0,0,-.38])
    parts[4].apply_translation([0,0,.38])
    assert not seated(parts)


def test_arena():
    c = Counter()
    ridges = []
    for role,m in builder('savonlinna')():
        c[role] += 1
        if role=='chord':
            ridges.append(m.bounds[1,1])
    assert c['mast']==42 and c['hanger']==24 and c['fan']==363 and c['drift']==132
    assert c['bench']==864 and c['pipe']==65 and c['tread']==288
    assert c['seam']+c['copper']==19456
    assert np.allclose(ridges,np.repeat([peak(i)+.58 for i in range(33)],2))
