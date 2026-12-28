from collections import Counter
import numpy as np
import pytest
from core.architecture.matsushima import bent, crossing
from core.architecture.timber_monuments import builder


def fits(cap,hanger,key):
    lo,hi = cap.bounds[:,1]
    y = hi if key.centroid[1]>hi else lo
    for z in (-.16,.16):
        for x in hanger.bounds[:,0]:
            for h in (lo,hi):
                if not np.isclose(cap.vertices,[x,h,z]).all(1).any():
                    return False
        for x in key.bounds[:,0]:
            edge = key.vertices[np.isclose(key.vertices[:,0],x)]
            for a,b in zip(*[sorted(edge[np.isclose(edge[:,2],end),1]) for end in key.bounds[:,2]]):
                h = np.interp(z,key.bounds[:,2],[a,b])
                if not np.isclose(hanger.vertices,[x,h,z]).all(1).any():
                    return False
        if not np.isclose(edge[:,1],y).any():
            return False
    return np.isclose(key.bounds[:,2],[-.62,.62]).all()


@pytest.mark.parametrize('axis',np.eye(3))
@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('side',[4,7])
@pytest.mark.parametrize('end',[0,1])
def test_suspension(axis,part,side,end):
    pieces = [m for _,m in bent()]
    joint = [pieces[2+end],pieces[side],pieces[side+1+end]]
    assert fits(*joint)
    joint[part].apply_translation(.05*axis)
    assert not fits(*joint)


def test_crossing():
    boards = [m.bounds[:,2] for r,m in crossing() if r=='plank']
    assert np.allclose(boards,np.column_stack((np.arange(4,34,.25),np.arange(4.25,34.25,.25))))
    c = Counter(r for r,m in builder('matsushima')())
    assert c['sling']==c['yoke']==24 and c['cotter']==96
    assert c['hanger']==c['pile']==48 and c['plank']==480
