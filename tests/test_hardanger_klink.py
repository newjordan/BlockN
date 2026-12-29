from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hardanger_klink import knee, crown, strake
from core.architecture.timber_monuments import builder


def check(parts,t):
    mast,beam,key,curve,leg = parts
    def hit(m,*p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,y,z in product((11,12),(13,14),(-.25,.25)):
        hit(mast,x,y,z)
        hit(beam,x,y,z)
    for m,d in [(key,1),(beam,.25)]:
        for y,z in product((13.3,13.7),(-d,d)):
            hit(m,12,y,z)
            hit(m,12.36+t*z,y,z)
    for z in (-.32,.32):
        hit(curve,8.2,13,z)
        hit(curve,11,8,z)
    for x,z in product((8,8.5),(-.3,.3)):
        hit(leg,x,14,z)
        hit(leg,x,crown(x),z)


@pytest.mark.parametrize('t',[.05,.1,.16])
def test_draw(t):
    parts = [m for _,m in knee(t)]
    check(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert parts[1].volume+parts[2].volume==pytest.approx(3*.92+2*.5+.36*.4*1.5)


@pytest.mark.parametrize('i,k',list(product(range(5),range(3))))
def test_damage(i,k):
    parts = [m for _,m in knee()]
    parts[i].apply_translation(.04*np.eye(3)[k])
    with pytest.raises(AssertionError):
        check(parts,.1)


def test_knuckles():
    for i in range(23):
        x = i/2
        levels = crown(x+np.arange(4)/2)+.65
        a,b = strake(levels[:3],x),strake(levels[1:],x+.5)
        for m in (a,b):
            assert m.volume==pytest.approx(.1)
            for dx,z in product((0,.08),(0,1)):
                p = [x+.5+dx,levels[1]+.1+2*dx*(levels[2]-levels[1]),z]
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


def test_vaults():
    counts = Counter(role for role,_ in builder('hardanger_klink')())
    assert counts['draw']==counts['haunch']==counts['hammer']==50
    assert counts['rib']==88*25
    assert counts['tar']+counts['sea']==88*76
