from collections import Counter
import numpy as np
import pytest
from core.architecture.echigo_yuki import comb, scissors
from core.architecture.timber_monuments import builder


def fit(parts):
    corners = [set(map(tuple,m.vertices.round(7))) for _,m in parts]
    if len(parts)==2:
        assert len(corners[0]&corners[1])==12
    else:
        rail,tooth,lower,upper = corners
        assert len(rail&tooth)==16 and len(rail&upper)==8
        assert len(lower&upper)==12
        assert len(lower&tooth)==len(upper&tooth)==4


@pytest.mark.parametrize('piece',range(6))
@pytest.mark.parametrize('axis',range(3))
def test_damage(piece,axis):
    parts = list(comb() if piece<4 else scissors(.7))
    fit(parts)
    parts[piece%4][1].apply_translation(.047*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = list(comb())
    assert all(m.is_volume for _,m in parts)
    assert sum(m.volume for _,m in parts)==pytest.approx(
        .64*.36+.48*.36*1.34+.28*.36*.34+.74*.2*.18)


@pytest.mark.parametrize('m',[.55,.7,.85])
def test_half_lap(m):
    arms = list(scissors(m))
    fit(arms)
    for s,(_,arm) in zip((-1,1),arms):
        assert arm.is_volume
        x,y,z = arm.vertices.T
        tip = s*x>2
        assert np.allclose(y[tip],10+2*m*(10-abs(x[tip])))
        assert arm.volume==pytest.approx(.5*.64*(9+10/3)-.25*.64**2/(2*m))


def test_shrine():
    c = Counter(role for role,_ in builder('echigo_yuki')())
    assert c['rail']==c['tooth']==312 and c['kusabi']==624
    assert c['scissor']==36 and c['tread']==60 and c['katsuogi']==33
    assert c['snow']+c['ice']+c['frost']==14976
