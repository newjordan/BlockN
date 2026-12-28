from collections import Counter
import numpy as np
import pytest
from core.architecture.mino_lofts import deckle, roof
from core.architecture.timber_monuments import builder


def fitted(parts, lift):
    heel,a,b,cap,pin,button,stile = parts
    if not np.allclose([m.bounds.mean(0) for m in parts],
                       [[-1.5,.35,0],[-1.5,1.175,-.1975],[-1.5,1.175,.1975],
                        [-1.5,1.705,0],[-1.5,.8+lift,0],[-1.72,.8+lift,0],[-1.24,.8+lift,0]]):
        return False
    return (np.allclose([a.bounds[0,1],b.bounds[0,1]],heel.bounds[1,1]) and
            np.allclose([a.bounds[1,1],b.bounds[1,1]],cap.bounds[0,1]) and
            np.allclose(pin.bounds[:,0],[button.bounds[1,0],stile.bounds[0,0]]) and
            a.bounds[1,2]<pin.bounds[0,2]<pin.bounds[1,2]<b.bounds[0,2] and
            heel.bounds[1,1]-1e-8<=pin.bounds[0,1]<pin.bounds[1,1]<=cap.bounds[0,1]+1e-8)


@pytest.mark.parametrize('part',range(7))
@pytest.mark.parametrize('delta',np.vstack([np.eye(3),-np.eye(3)])*.04)
def test_damage(part,delta):
    parts = [m for _,m in deckle()][:7]
    assert fitted(parts,0)
    parts[part].apply_translation(delta)
    assert not fitted(parts,0)


def test_travel():
    for lift in np.linspace(0,.75,9):
        for tilt in np.linspace(-.6,.6,9):
            parts = [m for _,m in deckle(lift,tilt)]
            assert fitted(parts[:7],lift)
            assert min(m.bounds[0,1] for m in parts[6:8]+parts[14:])>0
            assert np.allclose(parts[4].bounds[:,1:],parts[12].bounds[:,1:])
    for args in [(-.01,0),(.76,0),(.5,.61)]:
        with pytest.raises(ValueError):
            list(deckle(*args))


def test_seats():
    for role,m in roof(18):
        if role in ('ridge','keta'):
            for x,y,z in m.vertices:
                if y>m.bounds[0,1]:
                    assert y==pytest.approx(21.5-.5*abs(x))


def test_exchange():
    counts = Counter(r for r,_ in builder('mino_lofts')())
    assert counts['paper']==3072 and counts['sheet']==160
    assert counts['bridge']==320 and counts['kawara']==23120
    assert counts['kusabi']==612 and counts['tread']==120
