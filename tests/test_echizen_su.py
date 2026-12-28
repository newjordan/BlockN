from collections import Counter
from math import pi
import numpy as np
import pytest
from core.architecture.echizen_su import fulcrum, cradle
from core.architecture.timber_monuments import builder


def fit(parts):
    bed,stile,pin,knife = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for s in (-1,1):
        for m in (bed,knife):
            has(m,[0,0,.32*s])
        for m in (bed,stile):
            for x in (-.2,.2):
                has(m,[x,-.55,.32*s])
                for _,y,z in pin.vertices:
                    has(m,[x,y,z])
    np.testing.assert_allclose(pin.bounds[:,0],[-.9,.9])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('index',range(4))
def test_damage(index,axis):
    parts = [m for _,m in fulcrum()]
    fit(parts)
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in fulcrum()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:3])==pytest.approx((1.5*1.25-.15+1.05)*.64+.3*.12*.14)


def test_sweep():
    for angle in np.linspace(-pi/8,pi/8,41):
        parts = list(cradle(angle))
        for role,m in parts:
            if role=='knife':
                x,y,_ = m.vertices.T
                assert (y>=.6*abs(x)-1e-10).all() and (y==0).sum()==2
            if role in ('handle','rim','bamboo'):
                assert m.bounds[0,1]>-.65
    with pytest.raises(ValueError):
        list(cradle(.4))


def test_river():
    c = Counter(r for r,_ in builder('echizen_su')())
    assert c['knife']==c['bed']==c['pin']==32 and c['bamboo']==1472
    assert c['ridge']==8 and c['kusabi']==240 and c['kawara']>32000
