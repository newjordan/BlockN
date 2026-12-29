from collections import Counter
import numpy as np
import pytest
from core.architecture.toyama_yuki import guide
from core.architecture.timber_monuments import builder


def fit(parts,h,d):
    rail,tail,dog,left,right,pin = parts
    for m,y,z in [(rail,0,0),(tail,h,-.5)]:
        assert np.allclose(m.bounds[0],[-.5,y,z])
        x,_,w = m.vertices.T
        assert set(x[w==.3].round(4)) >= {-.32,.32}
    assert np.allclose(dog.bounds.mean(0),[0,10,.67+d])
    assert np.allclose(pin.bounds.mean(0),[0,10,1.35])
    for s,m in [(-1,left),(1,right)]:
        assert np.allclose(m.bounds.mean(0),[s*.21,10,1.06])
    assert .74+d<=pin.bounds[0,2]+1e-9 and pin.bounds[1,2]<=1.4+d


@pytest.mark.parametrize('part',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in guide(6)]
    fit(parts,6,0)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,6,0)


def test_travel():
    for h,d in [(9,.56),(3,.55),(4,.57)]:
        with pytest.raises(ValueError):
            list(guide(h,d))
    for h in np.linspace(0,8,81):
        for d in ([.56] if h%2 else np.linspace(0,.56,8)):
            parts = [m for _,m in guide(h,d)]
            fit(parts,h,d)
            assert all(m.is_volume for m in parts)
            rail,tail,dog = parts[:3]
            if h%2:
                assert dog.bounds[0,2]>=tail.bounds[1,2]
            else:
                for y in dog.bounds[:,1]:
                    assert any(np.allclose(p,[.1,y,-.26]) for p in tail.vertices)
            assert rail.volume+tail.volume==pytest.approx(12*.6+16*.5+4*.3*.52-.2*.24*(.3+5*.56))


def test_precinct():
    c = Counter(role for role,_ in builder('toyama_yuki')())
    assert c['guide']==c['tail']==c['dog']==c['keeper']==72
    assert c['walk']==240 and c['kawara']==27864
