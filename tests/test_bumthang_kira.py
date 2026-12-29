from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.bumthang_kira import outrigger
from core.architecture.timber_monuments import builder


def fit(parts,t):
    jamb,arm,key = [m.vertices for _,m in parts]
    def corner(v,p):
        assert np.linalg.norm(v-p,axis=1).min()<1e-8
    for x,y,z in product((-.18,.18),(-.3,.3),(-.4,.4)):
        corner(jamb,[x,y,z])
        corner(arm,[x,y,z])
    for v,h in ((arm,.3),(key,.65)):
        for x,y in product((-.11,.11),(-h,h)):
            for z in (-.4,-.62-t*y):
                corner(v,[x,y,z])


@pytest.mark.parametrize('i,d',list(product(range(3),repeat=2)))
def test_damage(i,d):
    parts = list(outrigger())
    parts[i][1].apply_translation(np.eye(3)[d]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('t',[.04,.08,.12])
def test_stock(t):
    parts = list(outrigger(t))
    fit(parts,t)
    for _,m in parts:
        assert m.is_volume and m.body_count==1
    assert [m.volume for _,m in parts]==pytest.approx([
        (.9*5.5-.36*.6)*.8,.68*.9*2.5+.36*.6*1.4-.22**2*.6,.22**2*1.3])


def test_terraces():
    c = Counter(r for r,m in builder('bumthang_kira')())
    assert c['tusk']==c['arm']==c['jamb']==86
    assert c['sill']==308 and c['kawara']==11520
