from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.paro_mani import needle
from core.architecture.timber_monuments import builder


def fit(parts,d):
    for x in (-.25,.25):
        for sign in (-1,1):
            z = -4+sign*.1*(1+.8*x)
            for j,h in enumerate((.22,.5)):
                for m in (parts[j],parts[2]):
                    p = [x,h-1.12-d*(z+7.5)/7.5,z]
                    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for z,h in ((-5,.22),(-3,.5)):
            for m in parts[:2]:
                p = [x,h-1.12-d*(z+7.5)/7.5,z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('index,axis',list(product(range(3),repeat=2)))
def test_damage(index,axis):
    parts = [m for _,m in needle()]
    parts[index].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,6)


@pytest.mark.parametrize('d',range(5,10))
def test_stock(d):
    parts = [m for _,m in needle(d)]
    fit(parts,d)
    assert sum(m.volume for m in parts)==pytest.approx(.5*.72*8)
    assert all(m.is_volume for m in parts)
    assert parts[0].bounds[1,1]==pytest.approx(-.4)


def test_pilgrimage():
    c = Counter(role for role,_ in builder('paro_mani')())
    assert c['shuttle']==c['joist']==60
    assert c['bronze']==110 and c['tread']==149 and c['stringer']==8
