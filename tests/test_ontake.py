from collections import Counter
import numpy as np
import pytest
from core.architecture.ontake import seat
from core.architecture.timber_monuments import builder


def engaged(parts):
    left,right,step,key = parts
    for wood,z,sign in [(left,-1.35,-1),(right,1.35,-1),(step,0,1)]:
        if not np.isclose(wood.bounds[:,2].mean(),z):
            return False
        for x,y,_ in key.vertices:
            if y*sign>=0 and not np.any(np.linalg.norm(wood.vertices[:,:2]-[x,y],axis=1)<1e-7):
                return False
    return np.allclose(key.bounds[:,2],step.bounds[:,2])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',np.vstack((np.eye(3),-np.eye(3))))
def test_loose_spline(part,axis):
    parts = [m for _,m in seat()]
    assert engaged(parts)
    parts[part].apply_translation(.025*axis)
    assert not engaged(parts)


def test_ascent():
    counts = Counter()
    stairs,landings = [],[]
    for role,m in builder('ontake')():
        counts[role]+=1
        if role=='step':
            stairs.append(m.bounds)
        if role=='landing':
            landings.append(m.bounds)
    assert counts['spline']==counts['step']==360 and counts['tooth']==720
    assert counts['kawara']>=11520 and counts['pile']==84
    assert np.allclose(np.array(stairs)[:,1,1],np.arange(1,361)*.18)
    for k,run in enumerate(np.reshape(stairs,(6,60,2,3))):
        assert np.allclose(np.diff(run[:,0,0]),(-1)**k*.36)
        for end in (0,1):
            edge = run[-end,(end+k)%2,0]
            deck = np.array(landings[36*(k+end):36*(k+end+1)])
            assert np.allclose(deck[:,1-(end+k)%2,0],edge)
            assert np.allclose(deck[:,1,1],10.8*(k+end))
            assert deck[:,:,2].min()<=5*k-1.8 and deck[:,:,2].max()>=5*k+1.8
