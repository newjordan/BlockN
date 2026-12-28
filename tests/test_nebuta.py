from collections import Counter
import numpy as np
import pytest
from core.architecture.nebuta import fan, spin
from core.architecture.timber_monuments import builder


def check(parts,a):
    boss,socket,rib = [m.copy().apply_translation([0,0,-1]).apply_transform(spin(-a)) for m in parts]
    assert np.allclose(boss.bounds,[[-.65,-.65,-.09],[.65,.65,.09]])
    assert np.allclose(socket.bounds,[[-.26,.65,-.09],[.26,1.5,.09]])
    assert np.allclose(rib.bounds,[[-.16,.8,-.065],[.16,8,.065]])
    for m in (socket,rib):
        for y,w in [(.8,.09),(1.13,.09),(1.13,.16),(1.5,.16)]:
            for x in (-w,w):
                for z in (-.065,.065):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    assert socket.volume+rib.volume==pytest.approx(.52*.85*.18+.32*6.5*.13)


@pytest.mark.parametrize('s',[0,.5,1])
@pytest.mark.parametrize('i',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(s,i,axis):
    parts = [m for r,m in fan(s) if r in ('boss','socket','spoke')][-3:]
    check(parts,s*1.35)
    parts[i].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        check(parts,s*1.35)


def test_travel():
    for s in np.linspace(0,1,41):
        stock = list(fan(s))
        for i in range(11):
            leaf = stock[3+i*15:18+i*15]
            v = np.vstack([m.vertices for _,m in leaf])
            assert abs(v[:,2]-(i-5)*.2).max()<.091
            assert np.linalg.norm(v[:,:2],axis=1).max()<8.01
            tip = leaf[2][1].vertices @ spin(-(i-5)*.27*s)[:3,:3].T
            assert np.isclose(tip[:,1].max(),8)
    assert .21*np.cos(np.pi/8)>.19
    with pytest.raises(ValueError): list(fan(1.1))


def test_court():
    c = Counter(r for r,_ in builder('nebuta')())
    assert c['socket']==c['boss']==c['spoke']==88 and c['axle']==8
    assert c['hashira']==176 and c['kusabi']==352 and c['arch']==13440
    assert c['cord']==480 and sum(c.values())>45000
