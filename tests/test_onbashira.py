from collections import Counter
import numpy as np
import pytest
from core.architecture.onbashira import heel
from core.architecture.timber_monuments import builder


def seated(parts,a):
    left,right,pin,head,shoe,socket,fir = parts
    origin = pin.bounds.mean(0)-[.15,0,0]
    if not np.allclose(head.bounds.mean(0),origin+[-1.505,0,0]):
        return False
    for m,x in [(left,-1.17),(right,1.17),(shoe,0)]:
        v = m.vertices-origin
        hole = v[np.isclose(np.linalg.norm(v[:,1:],axis=1),.26)]
        if len(hole)!=96 or not np.allclose(hole.mean(0),[x,0,0]):
            return False
    axis = np.array([0,np.cos(a),np.sin(a)])
    for m,h in [(socket,1.7),(fir,21)]:
        if not np.allclose(m.bounds.mean(0),origin+(1.2+h/2)*axis):
            return False
    return True


@pytest.mark.parametrize('i',range(7))
@pytest.mark.parametrize('d',np.vstack([np.eye(3),-np.eye(3)]))
def test_damage(i,d):
    parts = [m for _,m in heel(.7)]
    assert seated(parts,.7)
    parts[i].apply_translation(.02*d)
    assert not seated(parts,.7)


def test_raise():
    assert .25<.26*np.cos(np.pi/48)
    length = []
    for a in np.linspace(0,np.pi/2,91):
        parts = [m for _,m in heel(a)]
        assert seated(parts,a)
        assert all(m.is_volume for m in parts)
        assert min(m.bounds[0,1] for m in parts[4:])> -1.6
        assert parts[4].bounds[1,0]<parts[1].bounds[0,0]
        axis = np.array([0,np.cos(a),np.sin(a)])
        assert max(parts[4].vertices@axis)==pytest.approx(1.2)
        for m in parts[5:]:
            assert min(m.vertices@axis)==pytest.approx(1.2)
        assert parts[5].volume+parts[6].volume*1.7/21==pytest.approx(24*.89**2*np.sin(np.pi/24)*1.7)
        length.append(np.linalg.norm([25-18*np.cos(a),4+18*np.sin(a)]))
    assert np.all(np.diff(length)>0)
    with pytest.raises(ValueError):
        list(heel(-.1))


def test_precinct():
    c = Counter(r for r,_ in builder('onbashira')())
    assert c['shoe']==c['fir']==c['axle']==4 and c['fall']==c['leg']==8
    assert c['seat']==384 and c['arm']==408
    assert c['kawara']==10240 and c['rafter']==5120
