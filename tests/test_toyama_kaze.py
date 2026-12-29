from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toyama_kaze import hinge, members
from core.architecture.timber_monuments import builder


def fit(parts):
    a,b,pin,cap = parts
    for side,m in enumerate((a,b)):
        x,y,z = m.vertices.T
        bore = np.isclose(np.hypot(x,z),np.sqrt(2)*.09,atol=1e-9)
        assert bore.sum()==24 and np.allclose(np.sort(y[bore]),np.repeat(range(side,6+side),4))
    for m,r,limits in ((pin,.089,[0,6.16]),(cap,.15,[6.16,6.25])):
        x,y,z = m.vertices.T
        assert np.allclose([y.min(),y.max()],limits)
        assert np.isclose(np.hypot(x,z),r).sum()==96


@pytest.mark.parametrize('angle',np.linspace(0,.85,18))
def test_fold(angle):
    parts = [m for _,m in hinge(angle)]
    fit(parts)
    for side,m in enumerate(parts[:2]):
        assert m.is_volume
        assert m.volume==pytest.approx(.32*(6*.18+3*.5)-3*.18**2)
        # At each height one solid ends at the stile, the other at its knuckle.
        # Separating plane normal to the short leaf: project the opposite stock.
        x,y,z = parts[1-side].vertices.T
        assert (x*np.sin(angle)+(-1)**side*z*np.cos(angle)).max()<.34


@pytest.mark.parametrize('i,k',list(product(range(4),range(3))))
def test_damage(i,k):
    parts = [m for _,m in hinge(.57)]
    parts[i].apply_translation(.02*np.eye(3)[k])
    with pytest.raises(AssertionError):
        fit(parts)


def test_avenues():
    assert builder('toyama_kaze') is members
    c = Counter(role for role,_ in members())
    assert c['pin']==c['wing']==c['heel']==140
    assert c['gold']==288 and c['paper']==280 and c['rack']==140
    assert c['mast']==218 and c['tread']==205
