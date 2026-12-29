from collections import Counter
import numpy as np
import pytest
from core.architecture.roros_vinter import bent, splice
from core.architecture.timber_monuments import builder


def vertex(m,p):
    assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


def check(parts):
    tail,socket,*dogs = [m for _,m in parts]
    for c,dog in zip((.4,1.2),dogs):
        for z in (-.4,.4):
            for m in (tail,socket):
                for s in (-1,1):
                    vertex(m,[.6,c+s*.264,z])
                vertex(m,[-.52,c-.16,z])
        assert np.allclose(dog.bounds,[[-.68,c-.24,-.59],[-.52,c-.08,.59]])


def lap(parts):
    legs = [m for r,m in parts if r=='leg']
    rails = [m for r,m in parts if r=='rail']
    for z,leg in zip((-6,6),legs):
        for f,rail in zip((.24,.51,.78),rails):
            for m in (leg,rail):
                for d in (-.42,.42):
                    vertex(m,[0,14*f,z+d])
                    vertex(m,[.42,14*f+.32,z+d])


@pytest.mark.parametrize('make,verify,index',[(splice,check,i) for i in range(4)]+
                         [(lambda:bent(14),lap,i) for i in (1,3,4,5,6)])
@pytest.mark.parametrize('axis',range(3))
def test_damage(make,verify,index,axis):
    parts = list(make())
    verify(parts)
    parts[index][1].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        verify(parts)


def test_volume():
    parts = list(splice())
    assert all(m.is_volume and m.body_count==1 for _,m in parts+list(bent(8)))
    assert sum(m.volume for _,m in parts)==pytest.approx(8*.8*1.6+2*.16**2*.38)
    for h in range(8,27):
        v = sum(m.volume for r,m in bent(h) if r in ('leg','rail'))
        assert v==pytest.approx(2*.84**2*(h-1.2)+3*.32*(14*.66-2*.84*.66))


def test_bourse():
    c = Counter(r for r,_ in builder('roros_vinter')())
    assert c['leg']==78 and c['rail']==117 and c['sill']==39
    assert c['tail']==c['socket']==72 and c['dog']==144
    assert c['king']==144 and c['copper']==2178
    assert sum(c[r] for r in ('snow','ice','frost','verdigris'))==41473
