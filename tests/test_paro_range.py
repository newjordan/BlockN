from collections import Counter
import numpy as np
import pytest
from core.architecture.paro_range import emblem, sockets
from core.architecture.timber_monuments import builder


def seated(parts):
    grip = parts[0]
    for s,root,pin in ((-1,*parts[1:3]),(1,*parts[3:])):
        for y,w in ((.5,.236),(1.2,.124),(.76,.1944),(.94,.1656)):
            for x in (-w,w):
                for z in (-.09,.09):
                    for m in (grip,root):
                        if not np.any(np.all(np.isclose(m.vertices,[x,s*y,z]),axis=1)):
                            return False
        if not np.allclose(pin.bounds,[[-.59,s*.85-.09,-.09],[.59,s*.85+.09,.09]]):
            return False
    return True


@pytest.mark.parametrize('index',range(5))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,shift):
    parts = [m for _,m in sockets()]
    assert seated(parts)
    parts[index].apply_translation(shift)
    assert not seated(parts)


def test_laminations():
    parts = [m for _,m in emblem()]
    assert all(m.is_volume for m in parts)
    assert np.isclose(sum(m.volume for m in parts[:5]),.9*2.4*.64+2*.28*.18**2)
    for i in range(2):
        prev = [-.124,.124]
        s = 2*i-1
        for j in range(16):
            a,b,c = parts[5+i*48+j*3:8+i*48+j*3]
            for left,right in ((a,b),(b,c)):
                assert sum(any(np.allclose(v,u) for u in right.vertices) for v in left.vertices)==4
            chord = np.vstack([m.vertices for m in (a,b,c)])
            edge = chord[np.isclose(chord[:,1],s*(1.2+7.6*j/16))]
            assert np.allclose([edge[:,0].min(),edge[:,0].max()],prev)
            prev = chord[np.isclose(chord[:,1],s*(1.2+7.6*(j+1)/16)),0]
            prev = [min(prev),max(prev)]
    parts[1].apply_transform(np.diag([-1,-1,1,1])).apply_translation([0,-1.7,0])
    assert not seated(parts)


def test_range():
    counts = Counter(r for r,m in builder('paro_range')())
    assert counts['grip']==30 and counts['root']==counts['drift']==60
    assert counts['seat']==784 and counts['tie']==120
