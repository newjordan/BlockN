from collections import Counter
import numpy as np
import pytest
from core.architecture.iwakura_inban import press
from core.architecture.timber_monuments import builder


def engaged(parts):
    for i,x in [(1,-1),(6,1)]:
        screw,nut = parts[i:i+2]
        if not np.allclose(screw.bounds,[ [x-.2,1,-.2],[x+.2,3.4,.2] ]):
            return False
        u,y,z = nut.vertices[:528].T
        phase = (-np.arctan2(z,u-x)/(2*np.pi)-(y-1)/.24)%1
        if not np.allclose(np.hypot(u-x,z),.146+.14*abs(phase-.5)):
            return False
        if not np.isclose(y.min(),parts[12].bounds[1,1]):
            return False
    return np.allclose(parts[12].bounds[:,[0,2]],[[-1.5,-.8],[1.5,.8]])


@pytest.mark.parametrize('i',[1,2,6,7,12])
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(i,delta):
    parts = [m for r,m in press(.375)]
    assert engaged(parts)
    parts[i].apply_translation(delta)
    assert not engaged(parts)


def test_stroke():
    for turns in np.linspace(0,5,81):
        parts = [m for r,m in press(turns)]
        assert engaged(parts)
        assert parts[12].bounds[0,1]==pytest.approx(1.2+.24*turns)
        assert parts[12].volume==pytest.approx(.28*(3*1.6-2*.46**2))
        assert parts[2].bounds[1,1]<parts[-1].bounds[0,1]
    with pytest.raises(ValueError):
        list(press(5.1))


def test_terraces():
    c = Counter(r for r,m in builder('iwakura_inban')())
    assert c['screw']==c['nut']==96 and c['platen']==48
    assert c['rod']==288 and c['tread']==220 and c['hashira']==162
    assert c['paper']+c['indigo']==2064 and c['kawara']==19440
