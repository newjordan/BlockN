from collections import Counter
from itertools import product
from math import pi
import numpy as np
import pytest
from core.architecture.inari_lavvu import fork, rotate
from core.architecture.timber_monuments import builder


def seated(parts):
    for i,(a,b) in enumerate([(-.42,18.24),(.2,18.74)]):
        for point in product((a,a+.22),(b,b+.22),(-2.35,-1.65)):
            for m in parts[:2]:
                assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-9
            dog = parts[i+2]
            assert np.linalg.norm(dog.vertices-[*point[:2],-3],axis=1).min()<1e-9


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in fork()]
    parts[i].apply_translation(.07*np.eye(3)[d])
    with pytest.raises(AssertionError):
        seated(parts)


def test_stock_and_three_mitres():
    parts = [m for _,m in fork()]
    seated(parts)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.3*(18*1.46+1.2*.76)+4*np.sqrt(3)*.7*1.2+2*.22**2*.54)
    rails = [dict(rotate(fork(),j*2*pi/3))['mitre'].vertices for j in range(3)]
    for i,a in enumerate(rails):
        dist = np.linalg.norm(a[:,None]-rails[i-1],axis=2)
        assert (dist<1e-9).sum()==12


def test_camp():
    c = Counter(role for role,m in builder('inari_lavvu')())
    assert c['fork']==c['mitre']==39 and c['dog']==78
    assert c['pole']==585 and c['seat']==1170 and c['lamp']==50
    assert c['welt']==13*(48*25-18)
