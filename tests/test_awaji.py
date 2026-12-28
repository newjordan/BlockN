from collections import Counter
import numpy as np
import pytest
from core.architecture.awaji import bearing, drum
from core.architecture.timber_monuments import builder


def seated(parts):
    for s,key in zip((1,-1),parts[1::2]):
        for t,half in zip((1,-1),parts[::2]):
            for x,z in ((.61,0),(.89,0),(.54,.32),(.96,.32)):
                for m in (key,half):
                    for y in (0,.6):
                        if not np.isclose(m.vertices,[s*x,y,t*z]).all(1).any():
                            return False
    return True


@pytest.mark.parametrize('index',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.03)
def test_damage(index,delta):
    parts = [m for _,m in bearing()]
    assert seated(parts)
    parts[index].apply_translation(delta)
    assert not seated(parts)


def test_box_conservation():
    parts = [m for _,m in bearing()]
    assert all(m.is_volume for m in parts)
    bore = 24*.31**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.6*(2.4*1.3-bore))


def test_sweep():
    (_,shaft),*panels = drum()
    points = np.vstack([m.vertices for _,m in panels])
    assert points[:,1].min()>.6 and points[:,1].max()<9.4
    # Entire moving envelope fits inside half the axis pitch at any phase.
    assert np.linalg.norm(points[:,::2],axis=1).max()<4.2
    for theta in np.linspace(0,2*np.pi,97):
        normal = np.array([np.cos(theta),np.sin(theta)])
        assert (shaft.vertices[:,::2]@normal).max()<.31*np.cos(np.pi/48)


def test_theatre():
    c = Counter(r for r,m in builder('awaji')())
    assert c['axle']==3 and c['back']==c['front']==6 and c['butterfly']==12
    assert c['box']==36 and c['spoke']==27 and c['tread']==10
    assert sum(c[r] for r in 'sky dawn dusk sea foam sun snow peak'.split())==9720
