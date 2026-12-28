from collections import Counter
import numpy as np
import pytest
from core.architecture.nanajuto import mast, suspension
from core.architecture.timber_monuments import builder


def seated(stock,bar):
    # Each pierced piece must supply all eight corners of its portion of the drive.
    if not np.allclose([m.bounds[:,0].mean() for m in stock],bar.bounds[:,0].mean()+np.array([0,-1.175,1.175])):
        return False
    for m in stock:
        x,y,z = m.vertices.T
        left,right = m.bounds[:,0]
        if right-left>1.2+1e-6:
            return False
        if m.extents[1]<5:
            left,right = x[y>60].min(),x[y>60].max()
        if left<bar.bounds[0,0] or right>bar.bounds[1,0]:
            return False
        for u in (left,right):
            for _,v,w in bar.vertices:
                if not np.isclose(m.vertices,[u,v,w],atol=1e-7,rtol=0).all(1).any():
                    return False
    return True


def locked(lower,key,upper):
    def shared(m):
        return sum(np.isclose(m.vertices,p,atol=1e-7,rtol=0).all(1).any() for p in key.vertices)
    return shared(lower)==16 and shared(upper)==8


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('part',range(7))
def test_damage(axis,part):
    logs = [m for _,m in mast(0)]
    bar,a,_,b = [m for _,m in suspension()][:4]
    stock = [logs[-1],a,b]
    assert locked(*logs[:3]) and seated(stock,bar)
    (logs[:3]+stock+[bar])[part].apply_translation(axis*.04)
    assert not (locked(*logs[:3]) and seated(stock,bar))


def test_precinct():
    count = Counter()
    logs = []
    for role,m in builder('nanajuto')():
        count[role] += 1
        if role in ('heart','drive'):
            logs.append(m)
    for start in (0,7):
        for j in (0,2,4):
            i = start+j
            assert locked(*logs[i:i+3])
        volume = sum(m.volume for m in logs[start:start+7])
        assert volume==pytest.approx(61*1.2**2-.44*.4*1.2+3*.48*.28*.4)
    assert count['heart']==8 and count['drive']==6 and count['hanger']==4
    assert count['kurin']==18 and count['pillar']==112 and count['kawara']>15000
