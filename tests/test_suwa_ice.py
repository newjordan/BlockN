from collections import Counter
import numpy as np
import pytest
from core.architecture.suwa_ice import runner
from core.architecture.timber_monuments import builder


def fitted(parts):
    sole,keel,*stops = parts
    for m in (sole,keel):
        for y,w in ((.18,.1),(.52,.175)):
            for x in (-w,w):
                for z in (-3,2.8):
                    if not np.any(np.all(np.isclose(m.vertices,[x,y,z]),axis=1)):
                        return False
    for pin,z in zip(stops,(-2,2),strict=True):
        if not np.allclose(pin.bounds,[[-.44,.3,z-.05],[.44,.4,z+.05]]):
            return False
        for y in (.3,.4):
            for end in (z-.05,z+.05):
                for m,w in ((sole,.1+.075*(y-.18)/.34),(keel,.32)):
                    for x in (-w,w):
                        if not np.any(np.all(np.isclose(m.vertices,[x,y,end]),axis=1)):
                            return False
    return True


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.02)
def test_damage(i,delta):
    parts = [m for _,m in runner()]
    assert fitted(parts)
    parts[i].apply_translation(delta)
    assert not fitted(parts)


def test_blind_slide():
    parts = [m for _,m in runner()]
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.64*.76*6+2*.24*.1**2)
    sole,keel = parts[:2]
    # After pulling the stops the tongue must remain within the sloped
    # cheek planes and never cross the closed end of the channel.
    tongue = sole.vertices[sole.vertices[:,1]>.18]
    for travel in np.linspace(0,6,121):
        x,y,z = (tongue-[0,0,travel]).T
        assert np.all(z<=2.8) and np.all(abs(x)<=.1+.075*(y-.18)/.34+1e-9)
    assert z.max()<keel.bounds[0,2]
    sole.apply_scale([1,1,-1])
    assert not fitted(parts)


def test_court():
    c = Counter(r for r,_ in builder('suwa_ice')())
    assert c['sole']==c['keel']==60 and c['stop']==120
    assert c['axle']==150 and c['lamp']+c['silk']==600
    assert c['cedar']+c['bark']==34560 and c['kurin']==9
