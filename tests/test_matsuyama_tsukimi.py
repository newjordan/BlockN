from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.matsuyama_tsukimi import RAYS, fan, members, root
from core.architecture.timber_monuments import builder


def hit(mesh,x,y,z):
    assert np.linalg.norm(mesh.vertices-[x,y,z],axis=1).min()<1e-8


def check(i,sleeve,arm,key,comb):
    for m,w in [(sleeve,.4),(arm,.22),(key,.475)]:
        assert m.is_volume
        for x,y,s in product((-w,w),(-.14,.14),(-1,1)):
            z = s*(.12+.07*x)
            hit(m,x+i*(1+.06*z),y,z)
    for x,y,z in product((-.22,.22),(-.4,.4),(-.8,.8)):
        hit(sleeve,x+i*(1+.06*z),y,z)
    for x,z in product((-.22,.22),(9,9.6)):
        for m in (arm,comb):
            hit(m,x+i*(1+.06*z),0,z)


@pytest.mark.parametrize('i',RAYS)
def test_registration(i):
    parts = list(dict(root(i)).values())
    comb = dict(fan())['comb']
    check(i,*parts,comb)
    assert comb.is_volume
    assert comb.volume==pytest.approx(14*.6*.8-9*.44*.6*.4)
    sleeve,arm,key = parts
    assert sleeve.volume==pytest.approx(.8*1.3*1.6-.44*.8*1.6-.36*.28*.24)
    assert arm.volume==pytest.approx(.44*(.8*12-.28*.24-.4*.6))
    assert key.volume==pytest.approx(.95*.28*.24)


@pytest.mark.parametrize('j,d',list(product(range(4),range(3))))
def test_damage(j,d):
    parts = [*dict(root(-3)).values(),dict(fan())['comb']]
    parts[j].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(-3,*parts)


def test_reversed_key():
    sleeve,arm,_ = dict(root(4)).values()
    with pytest.raises(AssertionError):
        check(4,sleeve,arm,dict(root(4,-.07))['draw'],dict(fan())['comb'])


def test_theatre():
    assert builder('matsuyama_tsukimi') is members
    n = Counter(r for r,_ in members())
    assert n['moon']==n['comb']==7 and n['stay']==14
    assert n['draw']==n['ray']==n['sleeve']==63 and n['kawara']>14000
