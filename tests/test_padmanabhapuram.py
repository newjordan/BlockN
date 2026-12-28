from collections import Counter
import numpy as np
import pytest
from core.architecture.padmanabhapuram import console, roof
from core.architecture.timber_monuments import builder


def seated(parts):
    for i,m in enumerate(parts):
        x,y,z = m.vertices.T
        u = z-.43*y
        for sign in (-1,1):
            if i>=2 and i!=(sign+5)//2:
                continue
            mask = (abs(u-.11*sign)<.075)&(abs(y)<.1)
            if mask.sum()!=8:
                return False
            if not np.allclose(abs(u[mask]-.11*sign),.05):
                return False
            if not np.allclose(abs(y[mask]),.055*(1+sign*x[mask])):
                return False
    return True


@pytest.mark.parametrize('axis',np.vstack([np.eye(3),-np.eye(3)]))
@pytest.mark.parametrize('member',range(4))
def test_damage(axis,member):
    parts = [m for _,m in console()]
    assert seated(parts)
    parts[member].apply_translation(.024*axis)
    assert not seated(parts)


def test_raked_lap():
    arm,back,inner,outer = [m for _,m in console()]
    union = .28*(1.76*.32+1.67*.44-.32*.44)
    assert arm.volume+back.volume+inner.volume+outer.volume==pytest.approx(union+2*.2*.11*.1)
    for sign,pin in [(-1,inner),(1,outer)]:
        x,y,z = pin.vertices.T
        for t in np.linspace(0,.38,39):
            assert np.all(abs(y)<=.055*(1+sign*(x+sign*t))+1e-10)


@pytest.mark.parametrize('top',[True,False])
def test_hips(top):
    r = 7.85 if top else 4
    assert sum(m.volume for role,m in roof(12,6,1,top) if role=='kawara')==pytest.approx(
        .44*(14*8-(14-r)*(8-r)))


def test_wings():
    counts = Counter(role for role,_ in builder('padmanabhapuram')())
    assert counts['tread']==140 and counts['ridge']==4
    assert counts['back']==counts['inner']==counts['outer']==132
    assert counts['screen']==1716 and counts['slat']==858
    assert counts['kawara']==128*(26+22+18+14+24+20+2*(17+13))
