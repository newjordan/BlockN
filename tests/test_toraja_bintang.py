from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.toraja_bintang import saddle, height
from core.architecture.timber_monuments import builder


def fit(parts,p):
    for i,a in ((1,-12),(5,12)):
        for n,s in enumerate((-1,1)):
            for u,v,w in product((-1,1),repeat=3):
                z = a+s*.36+w*p
                for index,r in ((0,.32),(i,.32),(i,.76),(i+1+n,1)):
                    x = r*u
                    y = height(z)-1+v*p+.18*s*x
                    assert np.linalg.norm(parts[index][1].vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('p',[.06,.1,.14])
def test_saddle(p):
    parts = list(saddle(p))
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    gross = 38*.64*1.1+2*(1.52*1.5*(height(12)-2.05)+.88*1.5*1.1+1.8)
    assert sum(m.volume for _,m in parts)==pytest.approx(gross+4*.48*(2*p)**2)


@pytest.mark.parametrize('i,d',list(product([0,1,2,3,5,6,7],range(3))))
def test_damage(i,d):
    parts = list(saddle())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.1)


def test_village():
    c = Counter(r for r,m in builder('toraja_bintang')())
    assert c['fork']==16 and c['spine']==8 and c['peg']==32
    assert c['rib']==608 and c['tread']==160 and c['stilt']==120
    assert c['reed']+c['bamboo']+c['straw']==8*2*36*31
