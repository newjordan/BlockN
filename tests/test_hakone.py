from collections import Counter
import numpy as np
import pytest
from core.architecture.hakone import barrier
from core.architecture.timber_monuments import builder


def locked(parts):
    boom,back,left,front,right,axle,bolt = parts
    for pin,x in [(axle,0),(bolt,.9)]:
        if not np.allclose(pin.center_mass,[x,0,0]):
            return False
        for stock,z in [(boom,0),(back,-.32),(front,.32)]:
            d = np.linalg.norm(stock.vertices[:,:2]-pin.center_mass[:2],axis=1)
            if np.isclose(d,.164).sum()!=64 or not np.isclose(stock.center_mass[2],z):
                return False
    for weight,s in [(left,-1),(right,1)]:
        if not np.allclose(weight.center_mass[:2],[-1.6,0]) or not np.isclose(min(weight.vertices[:,2]*s),.15):
            return False
    return True


@pytest.mark.parametrize('index',range(7))
@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(index,axis):
    parts = [m for _,m in barrier(0)]
    assert locked(parts)
    parts[index].apply_translation(axis*.02)
    assert not locked(parts)


def test_balance():
    for angle in np.linspace(0,.96,49):
        arm,back,left,front,right,pin,*bolt = [m for _,m in barrier(angle)]
        assert bool(bolt)==(angle==0)
        assert arm.is_volume and arm.euler_number==-2
        assert np.allclose(arm.volume*arm.center_mass+4*(left.volume*left.center_mass+right.volume*right.center_mass),0,atol=1e-10)
        assert left.bounds[1,0]<-.29 and left.bounds[0,1]>-2.35
        assert arm.bounds[1,1]+2.35<9.26
        assert max(np.linalg.norm(pin.vertices[:,:2],axis=1))<.164*np.cos(np.pi/32)


def test_pass():
    c = Counter(k for k,_ in builder('hakone')())
    assert c['boom']==3 and c['bolt']==1 and c['ballast']==6
    assert c['kawara']==10560 and c['pale']==576 and c['tread']==36
