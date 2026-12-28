from collections import Counter
import numpy as np
import pytest
from core.architecture.tsushima import fan, step
from core.architecture.timber_monuments import builder


def locked(parts):
    axle,bolt = parts[:2]
    for i in (2,6,10):
        eye,socket,web = parts[i:i+3]
        for ring,pin in ((eye,axle),(socket,bolt)):
            if not np.allclose(ring.bounds.mean(0)[1:],pin.bounds.mean(0)[1:]):
                return False
        for a,b in ((eye,web),(web,socket)):
            if not np.allclose(a.bounds[:,::2],b.bounds[:,::2]) or not np.isclose(a.bounds[0,1],b.bounds[1,1]):
                return False
        if i!=10:
            foot = parts[i+3]
            if not np.allclose(foot.bounds[:,::2],socket.bounds[:,::2]) or not np.isclose(foot.bounds[1,1],socket.bounds[0,1]):
                return False
    return np.allclose([axle.bounds.mean(0)[0],bolt.bounds.mean(0)[0]],parts[10].bounds.mean(0)[0])


@pytest.mark.parametrize('index',range(13))
@pytest.mark.parametrize('shift',np.vstack([np.eye(3),-np.eye(3)])*.05)
def test_damage(index,shift):
    p = [m for _,m in step()]
    assert locked(p)
    p[index].apply_translation(shift)
    assert not locked(p)


def test_strike():
    with pytest.raises(ValueError):
        list(step(.01,1.079))
    for a in np.linspace(0,np.pi/2,65):
        p = [m for _,m in step(a,1.08)]
        eye,socket,web = p[10:]
        assert np.isclose(socket.bounds.mean(0)[2],-1.08*np.sin(a))
        for m in (eye,socket,web):
            assert m.bounds[1,0] <= p[1].bounds[0,0]+1e-9
            assert m.bounds[0,1]>-2.6
        assert socket.volume == pytest.approx(.6*(.72**2-.16**2))
        assert .155*np.cos(np.pi/48)>.15
    for role,m in fan(np.pi/2,'red'):
        assert (m.bounds[0,1]==-2.6 if role=='foot' else m.bounds[0,1]>-2.6) and m.bounds[1,2]<=15.001


def test_fleet():
    c = Counter(r for r,_ in builder('tsushima')())
    assert c['mast']==c['bolt']==c['axle']==10
    assert c['yard']==130 and c['eye']==c['socket']==30
    assert c['keel']==190 and c['cord']==c['light']+c['red']+c['jade']
    assert c['kawara']>10000
