from collections import Counter
import numpy as np
import pytest
from core.architecture.oji_kitsune import lift
from core.architecture.timber_monuments import builder


def fit(parts, angle):
    a,h = 2.5*np.cos(angle),5*np.sin(angle)
    assert .5 < a-.27 < a+.27 < 2.6
    for role,m in parts:
        x,y,z = m.bounds.mean(0)
        if role in ('pivot','link'):
            assert x==pytest.approx(0,abs=1e-9)
            assert y/h%1==pytest.approx(.5)
            plane = (.1,.29,.1)[int(y/h)] if role=='link' else 0
            assert abs(z)==pytest.approx(plane)
            if role=='link':
                # All three bored centres must register with the pin lattice.
                for s in (-1,0,1):
                    c = [s*a,y+s*h/2*np.sign(z)]
                    radii = np.linalg.norm(m.vertices[:,:2]-c,axis=1)
                    assert np.isclose(radii,.1).sum()==16
                    assert radii.min()*np.cos(np.pi/8)>.09
        else:
            assert abs(x)==pytest.approx(0 if role=='hinoki' else a)
            assert abs(z)==pytest.approx(0 if role=='axle' else .6)
            assert y/h==pytest.approx(round(y/h))


@pytest.mark.parametrize('index',range(29))
@pytest.mark.parametrize('axis',range(3))
def test_damage(index,axis):
    parts = list(lift(.9))
    fit(parts,.9)
    parts[index][1].apply_translation(.059*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.9)


def test_travel():
    for angle in np.linspace(.43,1.18,51):
        parts = list(lift(angle))
        fit(parts,angle)
        for role,m in parts:
            if role=='hinoki':
                assert m.volume==pytest.approx((6*.84-2*2.1*.4)*.3)
            elif role=='shoe':
                assert m.volume==pytest.approx((.54*.4-2*np.sqrt(2)*.01)*.3)
    for angle in (.42,1.2):
        with pytest.raises(ValueError):
            list(lift(angle))


def test_avenue():
    counts = Counter(role for role,_ in builder('oji_kitsune')())
    assert counts['paper']==1170 and counts['mat']==1296
    assert counts['link']==54 and counts['shoe']==72 and counts['hinoki']==36
    assert counts['kawara']==41472 and counts['bridge']==432
