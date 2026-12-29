from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.trongsa_gar import corbel, roof
from core.architecture.timber_monuments import builder


def seats(parts,f):
    for n in range(2):
        for m,x,s,t in product(parts[n:n+2],[-.36,.36],[-1,1],[0,1]):
            point = [x,.5*(n+1)+.2*t,.6+n+s*(.25+t*f)]
            assert np.linalg.norm(m.vertices-point,axis=1).min()<1e-7


@pytest.mark.parametrize('f',[.04,.09,.14])
def test_slide(f):
    parts = [m for _,m in corbel(f)]
    seats(parts,f)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.72*.5*(4+5.25+6.5))


@pytest.mark.parametrize('i,axis',list(product(range(3),repeat=2)))
def test_damage(i,axis):
    parts = [m for _,m in corbel()]
    parts[i].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        seats(parts,.09)


def test_seams():
    tiles = [m.vertices for r,m in roof(10,9,0) if r in ('copper','jade','sea')]
    for i,a in enumerate(tiles):
        for step,ok in [(1,i%9!=8),(9,i%360<351),(360,i<360 and i%9==0)]:
            if ok:
                assert (np.linalg.norm(a[:,None]-tiles[i+step],axis=2)<1e-7).sum()==4


def test_court():
    c = Counter(r for r,m in builder('trongsa_gar')())
    assert c['root']==c['elbow']==c['nose']==33*9
    assert c['copper']==9*80+3*56
    assert c['board']==33
