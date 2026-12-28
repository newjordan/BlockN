from collections import Counter
import numpy as np
import pytest
from core.architecture.saimaa import davit, boat
from core.architecture.timber_monuments import builder


def seated(parts):
    mast,arm,low,high = parts
    for m in (mast,arm):
        for x in (-.16,.16):
            for y in (7.2,7.5):
                for z in (-.22,.22):
                    if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                        return False
    for key,y in [(low,7.2),(high,7.5)]:
        for z in (-.75,.75):
            for x in (-.16,.16):
                for h in (y,7.35+.12*z):
                    if not np.any(np.all(np.isclose(key.vertices,[x,h,z]),axis=1)):
                        return False
    return True


@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in davit()]
    assert seated(parts)
    parts[index].apply_translation(.02*axis)
    assert not seated(parts)


def test_lock():
    mast,arm,low,high = [m for _,m in davit()]
    assert mast.euler_number==-4 and arm.euler_number==0
    assert mast.volume+arm.volume+(low.volume+high.volume)/1.5==pytest.approx(10+3*.44*.7)
    for d in np.linspace(0,1.25,51):
        for key,sign in [(low,1),(high,-1)]:
            x,y,z = key.copy().apply_translation([0,0,d*sign]).vertices.T
            assert np.all(sign*(7.35+.12*z-y)>=.12*d-1e-9)
            assert y.min()>=7.2 and y.max()<=7.5


def test_halls():
    c = Counter(k for k,_ in builder('saimaa')())
    assert c['davit']==c['mast']==c['oak']==c['birch']==c['rope']==12
    assert c['rib']==1440 and c['sling']==6 and c['principal']==66
    assert sum(c[k] for k in ('slate','tar','blue'))==19200
    for lift in (1,2.3,3.5):
        for role,m in boat(lift):
            if role=='rope':
                assert m.bounds[1,1]==7
                assert 1<abs(m.centroid[0])<3 and abs(m.centroid[2])==pytest.approx(6)
