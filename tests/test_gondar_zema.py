from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.gondar_zema import splice, L
from core.architecture.timber_monuments import builder


def register(parts):
    for j,y in enumerate((8.45,8.75)):
        for z,s in product((-.29,.29),(-1,1)):
            point = [s*.13*(1-.32*z)*(1-z/12),y,z-12]
            for m in (parts[j],parts[2],parts[3]):
                assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in splice()]
    parts[i].apply_translation(np.eye(3)[d]*.06)
    with pytest.raises(AssertionError):
        register(parts)


def test_stock():
    parts = [m for _,m in splice()]
    register(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    def width(z):
        return .26*(1-.32*z)*(1-z/12)
    tails = sum(.15*(b-a)*(width(a)+width(b)) for a,b in [(-1,-.6),(.6,.8)])
    assert sum(m.volume for m in parts)==pytest.approx(7+2*L*1.2**2+tails)


def test_mountain():
    counts = Counter()
    for role,m in builder('gondar_zema')():
        counts[role]+=1
        m.apply_translation(-m.vertices[0].copy())
    assert counts['mast']==9 and counts['tread']==85
    assert counts['lower']==counts['upper']==counts['juniper']==counts['wedge']==144
    assert counts['rib']==2880 and sum(counts[k] for k in ('straw','honey','reed','umber'))==34560
