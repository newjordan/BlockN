from collections import Counter
import numpy as np
import pytest
from core.architecture.thingvellir_log import members, scarf, trestle
from core.architecture.timber_monuments import builder


def fit(bridge,left,a,right,b,front,back):
    def check(m,*point):
        assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-8
    for s,tail,dog in ((-1,left,a),(1,right,b)):
        for z in (-.5,.5):
            for x in (3.2,4.8):
                for y in (.35,.65):
                    for m in (bridge,tail):
                        check(m,s*x,y,z)
        for z in (-.15,.15):
            for x in (3.85,4.15):
                for m,y in ((tail,0),(bridge,1),(dog,-.3),(dog,1.3)):
                    check(m,s*x,y,z)
    for m in (front,back):
        for y in (4,6):
            check(m,0,y,0)


def stock():
    return [m for r,m in [*scarf(),*trestle()] if r!='ishi']


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(7))
def test_damage(axis,part):
    pieces = stock()
    fit(*pieces)
    pieces[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*pieces)


def test_cut_volume_and_missing_hook():
    pieces = stock()
    bridge,left,a,right,b,front,back = pieces
    assert all(m.is_volume for m in pieces)
    assert bridge.volume+left.volume+right.volume+2*.3**2==pytest.approx(22)
    for m in (front,back):
        assert m.volume==pytest.approx(.72*(10*.8-2*.4))
    left.vertices[np.isclose(left.vertices[:,1],.65),1]=.48
    with pytest.raises(AssertionError):
        fit(*pieces)


def test_courts():
    assert builder('thingvellir_log') is members
    c = Counter(r for r,m in members())
    assert c['bridge']==99 and c['dog']==198 and c['leg']==396
    assert c['bark']==9504 and c['moss']+c['heath']+c['sod']==28512
