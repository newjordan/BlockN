from collections import Counter
import numpy as np
import pytest
from core.architecture.hoian import crown, rib
from core.architecture.timber_monuments import builder


def fits(parts):
    for i,key in enumerate(parts[21:23]):
        x,y,z = key.vertices.T
        if not (np.allclose(key.bounds[:,0],[-.82+1.3*i,-.48+1.3*i]) and
                np.allclose(abs(y-.5),.19+.1*z) and np.allclose(abs(z),.85)):
            return False
        for j,(a,b) in enumerate([(-.6,-.3),(-.3,.3),(.3,.6)]):
            for k in range(2):
                lip = parts[7*j+3+2*i+k]
                u,v,w = lip.vertices.T
                if not (np.allclose(lip.bounds[:,0],key.bounds[:,0]) and
                        np.allclose(lip.bounds[:,2],[a,b]) and
                        np.allclose(v,np.where(v==k,k,.5+(2*k-1)*(.19+.1*w)))):
                    return False
    return np.allclose(parts[-1].bounds,[[-.98,.225,.85],[.98,.775,1.08]])


@pytest.mark.parametrize('index',[7*j+k for j in range(3) for k in range(3,7)]+[21,22,23])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_key_damage(index,delta):
    parts = [m for r,m in crown()]
    assert fits(parts)
    parts[index].apply_translation(delta)
    assert not fits(parts)


def test_bearings():
    parts = [m for r,m in rib()]
    assert sum(m.volume for m in parts[:21])==pytest.approx(3*1.2-2*.34*.38*1.2)
    for arch,web in zip(parts[24:52:2],parts[25:52:2]):
        x,y,_ = arch.vertices[[2,6]].T
        u,v,_ = web.vertices[[0,4]].T
        assert np.allclose(np.interp(u,x,y),v)
        assert web.bounds[1,1]==parts[-1].bounds[0,1]


def test_precinct():
    c = Counter(r for r,m in builder('hoian')())
    assert c['bow']==12 and c['tine']==24 and c['arch']==c['web']==168
    assert c['stall']==32 and c['kawara']==25488
