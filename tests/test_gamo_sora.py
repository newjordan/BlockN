from collections import Counter
from itertools import product
from math import tan, pi
import numpy as np
import pytest
from core.architecture.gamo_sora import head, turn, basket
from core.architecture.timber_monuments import builder


def fit(parts,p):
    for i,a in enumerate((-.16,.16)):
        for u,v in product((-p,p),repeat=2):
            for m,d in ((0,.46),(1,.2),(2+i,.65)):
                for s in (-1,1):
                    delta = parts[m][1].vertices-[a+u,7.44+v,17+s*d]
                    assert np.linalg.norm(delta,axis=1).min()<1e-8


@pytest.mark.parametrize('p',[.05,.075,.11])
def test_curb(p):
    parts = list(head(17,7,p))
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for _,m in parts)
    expected = 34*tan(pi/16)*.92*.9+6.6*.92**2+.18*.64*.4+2*(2*p)**2*.38
    assert sum(m.volume for _,m in parts)==pytest.approx(expected)
    beam = parts[0][1]
    other = beam.copy().apply_transform(turn(1,16))
    for pt in beam.vertices[beam.vertices[:,0]>2]:
        assert np.linalg.norm(other.vertices-pt,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = list(head(17,7))
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.075)


def test_pick_reversal():
    it = basket(17,7,64)
    for j in range(2):
        for i in range(64):
            rib,pick = [next(it)[1].apply_transform(turn(-i,64)) for _ in range(2)]
            start = pick.vertices[np.isclose(pick.vertices[:,0],0)]
            y = start[:,1].mean()
            mid = rib.vertices[:,2].mean()
            assert y==pytest.approx(rib.vertices[:,1].mean())
            assert start[:,2].mean()-mid==pytest.approx(.112*(-1)**(i+j+1))


def test_compound():
    c = Counter(role for role,m in builder('gamo_sora')())
    assert c['curb']==c['eucalyptus']==80 and c['pin']==160
    assert c['rib']==64**2+48**2+3*32**2==sum(c[k] for k in ('red','black','cream','straw'))
    assert c['bench']==240 and c['capwood']==5
