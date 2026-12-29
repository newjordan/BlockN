from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.kartli_bani import course, skirt, rotate, TURN, LEVELS
from core.architecture.timber_monuments import builder


def fit(parts,r,w):
    for i in range(4):
        for k,beds in [(0,[.5,1]),(1,[0,1]),(-2,[0,.5])]:
            v = rotate(parts[(2*i+k)%8].copy(),-i*np.pi/2).vertices
            for y,a,b in product(beds,(-1,1),(-1,1)):
                d = w*(.8+.4*y)
                assert np.linalg.norm(v-[r+a*d,y,r+b*d],axis=1).min()<1e-9
                if k!=1:
                    assert np.linalg.norm(v-[r+a*.6,.5,r+b*.6],axis=1).min()<1e-9


@pytest.mark.parametrize('w',[.1,.18,.26])
def test_laps(w):
    for r in (16,16*.9**17):
        parts = [m for _,m in course(r,w)]
        fit(parts,r,w)
        assert all(m.is_volume and m.body_count==1 for m in parts)
        assert sum(m.volume for m in parts)==pytest.approx(4*((2*r+2)*1.2-1.44))


@pytest.mark.parametrize('i,d',list(product(range(8),range(3))))
def test_damage(i,d):
    parts = [m for _,m in course(16)]
    parts[i].apply_translation(.14*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,16,.18)


def test_twisted_eaves():
    for j in range(LEVELS):
        r = 16*.9**j
        for l in range(32):
            a,b = l/16-1,(l+1)/16-1
            m = skirt(r,a,b)
            assert m.is_volume
            n = rotate(skirt(.9*r,a,b),TURN).apply_translation((0,1,0))
            np.testing.assert_allclose(m.vertices[1::2],n.vertices[::2],atol=1e-10)


def test_halls():
    c = Counter(role for role,m in builder('kartli_bani')())
    assert c['drift']==c['heart']+c['cedar']==360
    assert c['slate']+c['ash']+c['copper']==11520
    assert c['post']==160 and c['seat']==2080
