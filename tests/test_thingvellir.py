from collections import Counter
import numpy as np
import pytest
from core.architecture.thingvellir import bent
from core.architecture.timber_monuments import builder


def fitted(parts):
    collar = parts[0]
    for s,i in [(-1,1),(1,3)]:
        cruck,tusk = parts[i:i+2]
        for a in (7.6,8.4):
            for y in (7.7,8.3):
                for z in (-.2,.2):
                    for m in (cruck,collar):
                        if not np.any(np.all(np.isclose(m.vertices,[s*a,y,z]),axis=1)):
                            return False
        x,y,z = tusk.vertices.T
        if not (np.allclose(abs(z),.11) and np.allclose(abs(y-8),.9)):
            return False
        for h in (7.7,8.3):
            for side in (-1,1):
                for outer in (False,True):
                    edge = (z*side>0)&((s*x>8.48)==outer)
                    if edge.sum()!=2:
                        return False
                    a,b = sorted(zip(y[edge],x[edge]))
                    point = [np.interp(h,[a[0],b[0]],[a[1],b[1]]),h,side*.11]
                    if not np.any(np.all(np.isclose(collar.vertices,point),axis=1)):
                        return False
    return True


def joint():
    return [m for role,m in bent() if role in ('cruck','collar','tusk')]


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,shift):
    parts = joint()
    assert fitted(parts)
    parts[index].apply_translation(shift)
    assert not fitted(parts)


def test_taper():
    parts = joint()
    assert parts[0].volume == pytest.approx(15.2*.72+2*(1.8*.6*.4-.34*.6*.22))
    assert parts[2].volume == pytest.approx(.34*1.8*.22)
    parts[2].apply_transform([ [1,0,0,0],[0,-1,0,16],[0,0,-1,0],[0,0,0,1] ])
    assert not fitted(parts)


def test_houses():
    counts = Counter()
    for role,m in builder('thingvellir')():
        counts[role]+=1
        if role in ('blade','cruck'):
            scale = m.extents[2]/.84
            x,y,z = m.vertices.T
            offset = {1.7:0,1.2:35,.8:59}[round(scale,1)]*np.sign(x.mean())
            level = (abs(x-offset)+y)/scale
            assert (np.isclose(level,19)).sum()==(8 if role=='cruck' else 4)
    assert counts['collar']==87 and counts['tusk']==174
    assert sum(counts[r] for r in ('grass','sod','moss'))==13920
